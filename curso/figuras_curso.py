#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figuras_curso.py — Generador de figuras del plan de rediseño MAV.

Genera las figuras del curso (PLAN_REDISENO_MAV.md) como PDF vectorial en
``graphs/`` y guarda todo dato crudo como CSV en ``data_curso/``.

DATOS CONGELADOS POR OMISIÓN. El paquete ``data_curso/bundle_2026A/`` es la
fuente del semestre: al arrancar se materializa en ``data_curso/`` y la salida
a la red queda CERRADA (``RedCerrada`` si algo intenta descargar). La descarga
en vivo es un ejercicio opcional y se pide a mano. Detalle y política:
``data_curso/bundle_2026A/LEEME.md``.

Uso:
    python figuras_curso.py                      # todas las figuras (congelado)
    python figuras_curso.py --solo NOMBRE        # una sola figura
    python figuras_curso.py --vivo               # abre la red
    python figuras_curso.py --vivo --refresh     # re-descarga todo
    python figuras_curso.py --verificar-datos    # data_curso/ vs manifiesto
    python figuras_curso.py --congelar-datos PAQ # refresca y congela paquete
Variables de entorno: MAV_DATOS=vivo (abre la red), MAV_BUNDLE=<paquete>.

Figuras obligatorias:
  1. graphs/fig_alfred_pib_2008q4.pdf  — PIB en tiempo real (ALFRED vs vigente)
  2. graphs/fig_peric_piric.pdf        — PERIC y PIRIC en escala log
  3. graphs/fig_hp_vs_hamilton.pdf     — HP vs Hamilton + sesgo de punto final
  4. graphs/fig_fernald_ptf.pdf        — PTF de Fernald: dtfp vs dtfp_util
  5. graphs/fig_gali_bq_horas.pdf      — Galí (1999): IRF de horas (BQ)
  6. graphs/fig_beveridge_eua.pdf      — Curva de Beveridge EUA
Figuras opcionales:
  7. graphs/fig_kaldor_ratios.pdf      — C/Y e I/Y reales MEX/USA/KOR
  8. graphs/fig_labor_share_klems.pdf  — Labor share crudo EU-KLEMS

Tanda 2 — figuras pendientes de los mazos A2, A3 y A4 (comentarios
"FIGURA PENDIENTE" en los .tex):
  9.  graphs/fig_urate_mex_usa.pdf            — desempleo trimestral MEX/USA
  10. graphs/fig_scb_participaciones.pdf      — C/Y e I/Y MEX/USA/KOR/DEU
  11. graphs/fig_termometros_incertidumbre.pdf— JLN, EPU y VIX en z-score
  12. graphs/fig_gar_densidades.pdf           — Growth-at-Risk: 3 densidades
  13. graphs/fig_pgd_fernald.pdf              — PGD sobre la PTF de Fernald
  14. graphs/fig_garch_sigma.pdf              — σ_t GARCH(1,1) del PGD
  14b. graphs/fig_tauchen_vs_rouwenhorst.pdf  — σ implícita de la cadena
      discretizada / σ incondicional, Tauchen (m=3) vs Rouwenhorst
  15. graphs/fig_bkk_quantity_anomaly.pdf     — anomalía cuantitativa BKK
      (matriz 12×12 completa: material de apéndice)
  15b. graphs/fig_bkk_anomalia_resumen.pdf    — la misma anomalía en versión
      legible en proyección: nube de las 66 correlaciones por par + media
  16. graphs/fig_shimer_f_s.pdf               — f y s método de Shimer
  17. graphs/fig_slutsky_ruido_vs_ciclo.pdf   — ruido promediado vs ciclo
  18. graphs/fig_margen_extensivo_intensivo.pdf (y su alias
      fig_margen_intensivo_extensivo.pdf)     — var(Δlog H) por márgenes
  19. graphs/fig_ip_share_pnfi.pdf            — inversión intangible / PNFI
  20. graphs/fig_lp_epu_indpro.pdf            — LP: INDPRO ante choque EPU
  21. graphs/fig_bbui_vs_epu.pdf              — (opcional) Beige Book vs EPU;
      omitida si no hay corpus local (scraping largo: mini-proyecto de A3)

Tanda 3 — figuras pendientes de los mazos B1 y B2 (comentarios
"FIGURA PENDIENTE" en los .tex):
  22. graphs/fig_tcu_indpro.pdf          — ciclos Hamilton de TCU e INDPRO
  23. graphs/fig_q_tobin_lp.pdf          — q de Tobin + LP de la inversión
  24. graphs/fig_ag_sigma_cy.pdf         — σ(Δlog c)/σ(Δlog y) por país (AG)
  25. graphs/fig_margen_ciclico.pdf      — ciclo del margen vs ciclo del PIB
  26. graphs/fig_abril2020_usa_mex.pdf   — abr. 2020: UNRATE EUA / prate MEX
  27. graphs/fig_flujos_cps.pdf          — p_UE y p_EU de los flujos CPS
  28. graphs/fig_shimer_puzzle.pdf       — puzzle de Shimer: σ(θ̂)/σ(Â)
  29. graphs/fig_eficiencia_matching.pdf — residuo de eficiencia del matching
  30. graphs/fig_ia_event_study.pdf      — event study IA × desempleo estatal
Figuras de MODELO (ahora en Python puro, sin Dynare — antes eran
material del instructor): ver Tanda 5.

Tanda 4 — "A5 + remate": figuras pendientes del mazo A5 (comentarios
"FIGURA PENDIENTE" en Slides05mav.tex) y regeneración de la Beveridge:
  31. graphs/fig_multiplicador_tres_vias.pdf — multiplicador impositivo:
      BP (Cholesky con θ), narrativa-LP (Romer–Romer) y proxy-SVAR
  32. graphs/fig_lp_vs_svar_gali.pdf   — LP-HAC vs Cholesky-SVAR (Galí)
  33. graphs/fig_fisher_fevd.pdf       — FEVD trivariado de Fisher (2006)
  34. graphs/fig_rz_multiplicadores.pdf— Ramey–Zubairy: lineal/umbral/logística
  34b. graphs/fig_rz_regimenes.pdf   — Ramey–Zubairy por régimen, todo interactuado
      (holgura contra sin holgura, con y sin la 2GM; bandas Anderson–Rubin)
  35. graphs/fig_austeridad_panel_lp.pdf — LP de panel Devries et al. (2011,
      act. 2020) con EE Driscoll–Kraay + forest plot
  36. graphs/fig_epu_mex_irf.pdf       — IP de México ante choque EPU MEX,
      Cholesky con los dos ordenamientos
  37. graphs/fig_ltui_banxico.pdf      — postura narrativa de Banxico
      (parquets locales; sin LTUI up/down disponible, se declara)
  (6) graphs/fig_beveridge_eua.pdf     — REGENERADA con cuatro episodios

Tanda 5 — figuras de MODELO (Python puro, sin Dynare ni MATLAB; calcan el
modelo y la notación de los frames de A2/A4/B2):
  38. graphs/fig_monopolistic_irf.pdf   — IRF de un RBC con competencia
      monopolista LINEALIZADO ante un choque al margen φ_t, resuelto con el
      solver de Klein (QZ) de puremacro (mazo B2; sustituye
      monopolisticIRF.png).
  39. graphs/fig_irf_sigma_rbc.pdf      — GIRF de un RBC NO lineal con
      volatilidad estocástica de dos estados ante un salto de σ_t; a primer
      orden el efecto es CERO, aquí se ve el término de precaución de orden
      superior por simulación Monte Carlo (mazo A4, mejora 7).
  40. graphs/fig_phase_diagram.pdf      — diagrama de fase (k,c) del modelo
      neoclásico determinista: lugares geométricos, estado estacionario y senda de silla
      (mazo A2; sustituye phaseDiagram.png).
  41. graphs/fig_neoclasico_pf_irf.pdf  — IRF de PREVISIÓN PERFECTA del
      modelo neoclásico ante un choque permanente a la PTF, resuelta por
      relajación (mazo A2; sustituye impulsoRespuesta1.png).

Tanda 5b — bloque RBC/Klein del mazo B2 (sustituyen los PNG heredados de
MATLAB). Llevan prefijo B2- porque son una serie propia: antes se
autonumeraban 42–52 y chocaban con las tandas 9–11 de arriba.
  B2-1.  graphs/fig_rbc_irf_ll.pdf                    — IRF, choque neutral
  B2-2.  graphs/fig_rbc_irf_transitorio.pdf           — choque TRANSITORIO
  B2-3.  graphs/fig_rbc_irf_ll_sensibilidad_nu.pdf    — IRF para tres ν
  B2-4.  graphs/fig_rbc_irf_ll_nn.pdf                 — neutral + no neutral
  B2-5.  graphs/fig_rbc_irf_nn_sensibilidad_nu.pdf    — IRF NN, tres ν
  B2-6.  graphs/fig_rbc_irf_nn_sensibilidad_sigma.pdf — IRF NN, tres σ_q
  B2-7.  graphs/fig_rbc_vd_ll_nn.pdf                  — VD neutral + NN
  B2-8.  graphs/fig_rbc_vd_nn_sensibilidad_nu.pdf     — VD, sensibilidad a ν
  B2-9.  graphs/fig_rbc_vd_nn_sensibilidad_sigma.pdf  — VD, sensib. a σ_q
  B2-10. graphs/fig_rbc_irf_multiple_shocks.pdf       — RBC fiscal, 4 choques
  B2-11. graphs/fig_rbc_vd_multiple_shocks.pdf        — VD del RBC fiscal

Bloque A2 — desigualdad salarial con lentes KORV:
  A2-KORV. graphs/fig_korv_prima_oferta.pdf — la carrera de Katz–Murphy
      (prima de cualificación contra oferta relativa) leída con KORV.

Tanda 9 — último ráster a color del curso:
  42. graphs/fig_prudencia.pdf          — prudencia (u'''>0) y ahorro
      precautorio: desigualdad de Jensen sobre u'(c) convexa (CRRA) frente
      a utilidad cuadrática con u'''=0, donde se vuelve igualdad (mazo A4;
      sustituye precautionarySavings.png).

Tanda 10 — capstone del mazo A4 (contabilidad del ciclo económico):
  A4-BCA. graphs/fig_bca_cunas_gr_covid.pdf — las tres cuñas medidas
      (eficiencia, trabajo, inversión) de EUA y España alrededor de la Gran
      Recesión y del COVID, a partir del panel local de investigación
      wedges_panel_BGP_clean_nu2.csv (sin red).

Tanda 12 — cierre nominal del mazo B2:
  43. graphs/fig_inflacion_2021_eua_mex.pdf — inflación general y
      subyacente de EUA y México, 2015–hoy, con la tasa de política de
      cada banco central (FEDFUNDS; interbancaria a 3 meses como proxy
      declarada de la tasa objetivo de Banxico).

Tanda 11 — bloque de economía pequeña y abierta del mazo B1:
  44. graphs/fig_soe_momentos.pdf       — cuatro momentos del ciclo abierto
      (σ(y), σ(c)/σ(y), σ(nx/y), corr(nx/y,y)) en cuatro emergentes y
      cuatro avanzados, OCDE QNA 1995--2019, filtro HP (mazo B1).
  45. graphs/fig_hist_inversion.pdf     — histograma estilizado de tasas de
      inversión planta–año con los momentos de Cooper–Haltiwanger (2006):
      inacción ~8%, picos >20% con ~25% de la inversión agregada (mazo B1).
  46. graphs/fig_mex_sigma_convenciones.pdf — σ(c)/σ(y) de México bajo diez
      fichas de medición defendibles (serie × ventana × filtro × ámbito de
      estimación de la tendencia): la respuesta cruza la línea 1.0 según
      cómo se mida (mazo B1).
  47. graphs/fig_soe_ratio_seccion_cruzada.pdf — σ(c)/σ(y) del ciclo HP en
      21 países, 1995–2019: México en la mediana de la muestra y ÚNICO
      compilado en volúmenes de base fija (PRICE_BASE=Q) (mazo B1).
  48. graphs/fig_mex_sigma_vintages.pdf — σ(c)/σ(y) de México recalculado 75
      veces sobre la MISMA ventana fija (1995Q1–2019Q4, n=100) con el mismo
      filtro: lo único que cambia es la EDICIÓN de los datos y el cociente
      cruza 1.0 en tres ediciones de 2023 (revisión escalonada: primero el
      consumo, tres meses después el PIB) (mazo B1).
  49. graphs/fig_base_fija_vs_encadenado.pdf — σ(c)/σ(y) de los CINCO países
      que la OCDE compila en base fija contra diez encadenados, ventana común
      2004Q1–2019Q4: la diferencia (+0.17) tiene el signo que predice la
      teoría del índice pero con n=5 no se distingue del ruido (mazo B1).
  50. graphs/fig_mex_encadenado_vs_base_fija.pdf — la sospecha de la base de
      precios, RESUELTA: se reconstruye el PIB encadenado de México a partir
      de los componentes del gasto en V y en Q (Laspeyres anual con solape
      anual, referencia 2018). Panel A valida la reconstrucción — la
      |diferencia| en el crecimiento anual crece con la distancia al año base
      (0.067/0.150/0.225/0.340 pp), que es la firma del arrastre de
      ponderaciones. Panel B da el resultado: sobre el ciclo las dos fórmulas
      son indistinguibles y el efecto sobre σ(c)/σ(y) es 0.001 (mazo B1).
  51. graphs/fig_ficha_medicion_ranking.pdf — la SÍNTESIS de la secuencia de
      medición: las siete decisiones de la ficha ordenadas por cuánto mueven
      σ(c)/σ(y) de México (serie 0.111, edición 0.093, COVID 0.091, 1994
      0.039, orden recortar/filtrar 0.009–0.029, filtro 0.008, fórmula del
      índice 0.001). La sospechosa inicial resulta ser la más pequeña de
      todas, y por un orden de magnitud (mazo B1).

Tanda 12 — mazo A6 (mercados incompletos, heterogeneidad y HANK). Las figuras
principales comparten UNA solución del Aiyagari estacionario, resuelta aquí con
puremacro.vfi (Tauchen + grillas endógenas + método de la lotería + bisección
en r) y cacheada en data_curso/a6_aiyagari_egm.npz:
  A6-1. graphs/fig_a6_lorenz_riqueza.pdf       — Lorenz de la riqueza:
      modelo resuelto frente a las Distributional Financial Accounts.
  A6-2. graphs/fig_a6_politica_ahorro.pdf      — g_a(a,z) para el z más bajo,
      el medio y el más alto, con la recta de 45 grados y la riqueza objetivo.
  A6-3. graphs/fig_a6_distribucion_riqueza.pdf — distribución estacionaria
      mu(a) y la masa puntual sobre la restricción de endeudamiento.
  A6-4. graphs/fig_a6_transicion_loteria.pdf   — convergencia dinámica por el
      método de la lotería hacia mu*(a) y masa en a=0 en el tiempo.
  A6-5. graphs/fig_a6_distribucion_conjunta.pdf — distribución conjunta mu(a,z),
      fracción restringida P(a=0|z) y riqueza media E[a|z] por productividad.
  A6-6. graphs/fig_a6_precautorio_horas.pdf    — jornada y tasa de equilibrio
      al cambiar el riesgo salarial, con productividad media constante.
  A6-7. graphs/fig_a6_distribucion_choques.pdf — dos transiciones de equilibrio
      con igual capital inicial y diferente concentración del patrimonio.
  A6-8. graphs/fig_a6_dos_activos.pdf          — HANK de dos activos (secuencia):
      hogares P-HtM/W-HtM, PMC por grupo y anticipación J^{C,Y}_{t,4}.
  A6-9. graphs/fig_a6_enigh_gradiente.pdf      — gradiente transversal de
      gasto/ingreso y gasto alimentario en México por quintil (ENIGH 2022).
  A6-10. graphs/fig_a6_transferencias_dos_activos.pdf — consumo e ingreso laboral
      en el equilibrio de dos cuentas tras un programa financiado por IVA.

Tanda 13 — revisión integrada de B1 (Slides 07), A4 (Slides 04) y B2 (Slides 08):
  B1-U.   graphs/fig_b1_tfp_util_bfk.pdf       — PTF cruda vs. ajustada por
      utilización (Basu–Fernald–Kimball, 1947–2019 y episodio 2007–2011).
  B1-SOE. graphs/fig_b1_soe_cross_country_nx.pdf — sección cruzada SOE de 48
      países (qna_gasto, 1995–2019): σ(c)/σ(y) frente a ρ(TB/Y, Y).
  A4-ACF. graphs/fig_a4_autocorrelograma_eua.pdf — autocorrelograma (k=1..12)
      y correlograma cruzado con el PIB (k=-6..+6) en EUA (1948–2019).
  B2-M.   graphs/fig_b2_margenes_paises.pdf    — ciclicidad del inverso del
      labor share (proxy de margen) en 37 países bajo Hamilton y HP.
  B2-I.   graphs/fig_b2_inflacion_paises.pdf   — inflación post-COVID y tasa
      de política monetaria en 6 economías (t01_monthly, 2019–2026).
  B2-CR.  graphs/fig_b2_calvo_vs_rotemberg.pdf — equivalencia local (π̄=0) y
      divergencia no lineal Calvo vs. Rotemberg con inflación positiva.
  B1-L.   graphs/fig_b1_labor_institutions.pdf — empleo, jornada y covarianza
      en Estados Unidos y México frente al reparto del modelo Cho–Cooley.
  B1-I.   graphs/fig_b1_cap_inv_occbin.pdf — inversión irreversible en el modelo
      con uso elegido, ante una innovación habitual y una prueba de tensión.
  A4-H.   graphs/fig_a4_produccion_domestica_ces.pdf — producción doméstica CES
      (base vs. alta sustituibilidad): reasignación de horas, volatilidad y FEVD.
  A4-V.   graphs/fig_a4_rbc_vs_datos.pdf — datos de EE. UU. con el filtro Hamilton frente
      al RBC divisible, loterías Hansen–Rogerson y modelo multichoque.
  A4-M.   graphs/fig_a4_monetario_miu_cia.pdf — extensiones monetarias al RBC ante
      choque monetario: MIU (Sidrauski) vs. CIA (Cooley–Hansen) e inflación de EE.
  B1-H.   graphs/fig_b1_home_prod_ces.pdf — producción doméstica CES (notación
      Mazo 7: l_m, l_d, s, v): reasignación, volatilidad y FEVD del choque e_h.
  B1-S.   graphs/fig_b1_soe_impulse_fevd.pdf — economía pequeña y abierta:
      capital de trabajo (Neumeyer–Perri), tendencia AG (FEVD) y TANK fiscal.
"""
from __future__ import annotations

from functools import lru_cache

import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# puremacro: solo lectura (REGLA: no modificar nada bajo puremacro/fetch/)
from puremacro.cycles import hamilton_filter
from puremacro.data import hp_filter
from puremacro.var.identify.bq import bq_svar

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
DATA = BASE / "data_curso"
GRAPHS = BASE / "graphs"
# Raíz del repositorio de puremacro derivada del paquete ya importado arriba,
# con opción de sobreescribirla mediante MAV_PUREMACRO_ROOT.
def _puremacro_root() -> Path:
    forzada = os.environ.get("MAV_PUREMACRO_ROOT")
    if forzada:
        return Path(forzada).expanduser().resolve()
    import puremacro as _pm
    # .../<repo>/puremacro/__init__.py  ->  <repo>
    return Path(_pm.__file__).resolve().parent.parent


PUREMACRO_ROOT = _puremacro_root()
GALI_CSV_SRC = PUREMACRO_ROOT / "puremacro" / "replication" / "data" / "gali1999.csv"
ENIGH_2022_NPZ = (
    PUREMACRO_ROOT / "puremacro" / "trade" / "_datafiles" / "enigh2022_household_policy.npz"
)
# Cache crudo de EU-KLEMS: no viaja con el curso ni se descarga (son cientos de MB).
# klems_labor_share() lee primero data_curso/klems_labor_share.csv y sólo llega aquí
# con --refresh, donde falla con un RuntimeError explícito. MAV_KLEMS_CACHE lo reapunta.
KLEMS_CACHE = Path(
    os.environ.get("MAV_KLEMS_CACHE", BASE / "data_curso" / "euklems_raw")
).expanduser().resolve()

# ---------------------------------------------------------------------------
# Paquete congelado: los datos del semestre mandan; la red es opcional
# ---------------------------------------------------------------------------
# Un laboratorio cronometrado con wifi institucional no puede depender de que
# FRED y la OCDE contesten, ni de que el vintage del día coincida con el de la
# clave de calificación. Por eso la prioridad está invertida: por omisión TODA
# lectura sale del paquete congelado data_curso/bundle_2026A/ y la red está
# CERRADA; salir a la red se pide explícitamente (--vivo, --refresh o
# MAV_DATOS=vivo) y es un ejercicio sobre revisiones de datos.
#
# Punto común de resolución: ruta_dato(nombre). El paquete se materializa en
# data_curso/ al importar el módulo, de modo que los ``cache.exists()`` que ya
# tenían todas las funciones de lectura encuentran el archivo congelado sin
# tocar una sola línea de esas funciones.
BUNDLE_NOMBRE = os.environ.get("MAV_BUNDLE", "").strip() or "bundle_2026A"
BUNDLE = DATA / BUNDLE_NOMBRE
MANIFIESTO = "manifest.csv"
_NO_SON_DATOS = {
    MANIFIESTO, "LEEME.md", ".DS_Store",
    "a1_hechos_estilizados.json", "a2_modelos_crecimiento.json", "a3_riesgo_incertidumbre.json",
}
_RED_ABIERTA = os.environ.get("MAV_DATOS", "").strip().lower() in {
    "vivo", "live", "red", "online"}
_SINCRONIZADO = False


class RedCerrada(RuntimeError):
    """Se intentó salir a la red con el curso en modo congelado."""


def red_abierta() -> bool:
    """¿Está permitido salir a la red en esta ejecución?"""
    return _RED_ABIERTA


def abrir_red(valor: bool = True) -> None:
    """Abre (o cierra) la salida a la red para el resto de la ejecución."""
    global _RED_ABIERTA
    _RED_ABIERTA = bool(valor)


def _aviso_red(destino: str) -> RedCerrada:
    return RedCerrada(
        f"modo congelado: se pidió descargar {destino!s:.120} y el paquete "
        f"{BUNDLE_NOMBRE} no trae ese archivo. Para descargar en vivo: "
        "python3 figuras_curso.py --vivo (o MAV_DATOS=vivo).")


# El candado vive en las dos primitivas de red que usan tanto este módulo como
# puremacro.fetch: urllib y requests. Se instala siempre y consulta la bandera
# en cada llamada, así que abrir_red() lo abre en caliente sin reimportar nada.
_urlopen_directo = urllib.request.urlopen


def _urlopen_vigilado(url, *args, **kwargs):
    if not _RED_ABIERTA:
        raise _aviso_red(getattr(url, "full_url", url))
    return _urlopen_directo(url, *args, **kwargs)


urllib.request.urlopen = _urlopen_vigilado

try:  # requests es la primitiva de los fetchers OCDE de puremacro
    import requests as _requests
except ImportError:  # pragma: no cover — entorno sin requests
    _requests = None
else:
    _session_request_directo = _requests.sessions.Session.request

    def _session_request_vigilado(self, method, url, *args, **kwargs):
        if not _RED_ABIERTA:
            raise _aviso_red(url)
        return _session_request_directo(self, method, url, *args, **kwargs)

    _requests.sessions.Session.request = _session_request_vigilado


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def sincronizar_datos(*, verbose: bool = True) -> dict[str, int]:
    """Materializa el paquete congelado en data_curso/.

    En modo congelado el paquete es la verdad: se restaura todo archivo que
    falte y todo archivo cuyo hash difiera (una descarga en vivo previa deja de
    contaminar la clase siguiente). En modo vivo no se toca nada — ahí el punto
    del ejercicio es justamente ver cómo cambia el dato.
    """
    global _SINCRONIZADO
    cuenta = {"restaurados": 0, "revertidos": 0, "intactos": 0}
    _SINCRONIZADO = True
    if _RED_ABIERTA or not BUNDLE.is_dir():
        return cuenta
    DATA.mkdir(exist_ok=True)
    for origen in sorted(BUNDLE.iterdir()):
        if not origen.is_file() or origen.name in _NO_SON_DATOS:
            continue
        destino = DATA / origen.name
        if not destino.exists():
            shutil.copy2(origen, destino)
            cuenta["restaurados"] += 1
        elif destino.stat().st_size != origen.stat().st_size or \
                _sha256(destino) != _sha256(origen):
            shutil.copy2(origen, destino)
            cuenta["revertidos"] += 1
            if verbose:
                print(f"  [revertido al paquete] {origen.name}")
        else:
            cuenta["intactos"] += 1
    if verbose and cuenta["restaurados"]:
        print(f"  [paquete {BUNDLE_NOMBRE}] {cuenta['restaurados']} archivo(s) "
              "restaurado(s) en data_curso/")
    return cuenta


def ruta_dato(nombre: str) -> Path:
    """Ruta del archivo de datos ``nombre``, con el paquete congelado primero.

    Punto común de resolución para todas las lecturas del curso. Devuelve
    siempre data_curso/<nombre> (destino único de lectura y escritura) tras
    asegurarse de que el paquete ya se materializó ahí.
    """
    if not _SINCRONIZADO:
        try:
            sincronizar_datos()
        except Exception as exc:  # noqa: BLE001 — nunca romper por el paquete
            print(f"  [aviso] paquete congelado no disponible: {exc}")
    DATA.mkdir(exist_ok=True)
    return DATA / nombre


# --- fichas del manifiesto -------------------------------------------------
# fuente y dataflow/ID de cada archivo del paquete. Las series de FRED se
# reconocen por el nombre del archivo (= identificador de la serie).
_FICHAS = {
    "alfred_pib_primeras_publicaciones.csv": (
        "ALFRED / Philadelphia Fed (Real-Time Data Set)",
        "A191RL1Q225SBEA, vintages 'advance' 2007Q1-2010Q4"),
    "philfed_routputMvQd.xlsx": (
        "Federal Reserve Bank of Philadelphia",
        "routputMvQd.xlsx (Real-Time Data Set for Macroeconomists)"),
    "quarterly_tfp.xlsx": (
        "FRBSF - John Fernald", "quarterly_tfp.xlsx"),
    "fernald_tfp.csv": (
        "FRBSF - John Fernald", "quarterly_tfp.xlsx, hoja 'quarterly'"),
    "gali1999.csv": (
        "Snapshot puremacro.replication (FRED OPHNFB/HOANBS/CNP16OV)",
        "replication/data/gali1999.csv"),
    "rz2018.csv": (
        "Snapshot puremacro.replication (Ramey-Zubairy 2018)",
        "replication/data/rz2018.csv"),
    "tax14_us_fiscal.csv": (
        "Snapshot puremacro.replication (tax14)",
        "replication/data/tax14_us_fiscal.csv"),
    "tax14_narrative_tax_shocks.csv": (
        "Snapshot puremacro.replication (Romer-Romer 2010)",
        "replication/data/tax14_narrative_tax_shocks.csv"),
    "dglp_consolidaciones_trimestrales.csv": (
        "Devries-Guajardo-Leigh-Pescatori (2011) via puremacro.narrative",
        "load_dglp_2011(flip_sign=False)"),
    "klems_labor_share.csv": (
        "EU KLEMS via puremacro.klems", "national_accounts.csv (cache local)"),
    # Panel de momentos KORV (Krusell-Ohanian-Rios-Rull-Violante 2000) que
    # leen el bloque 05 de Slides02 y las notas de Slides04/Slides07; copiado
    # al paquete congelado el 12-oct-2026 tal cual, sin recalcular.
    "korv_panel_klems.csv": (
        "EU KLEMS 2023 via puremacro.klems (precomputado offline)",
        "load_klems_panel, industria TOT -> momentos KORV anuales "
        "(dlog_ls_lu, dlog_ws_wu, dlog_ke_lu, ...); 25 economias, 1996-2021"),
    "ilostat_urate_mex_usa.csv": (
        "ILOSTAT LFS via puremacro.fetch.labor_ilostat",
        "fetch_ilostat_lfs_panel(MEX,USA)"),
    "oecd_qna_kaldor.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales",
        "DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR (USA,KOR: L; MEX: Q)"),
    "oecd_qna_scb.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales",
        "fetch_qna_expenditure(DEU)"),
    "oecd_qna_bkk.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales",
        "fetch_qna_expenditure(panel BKK)"),
    # El vintage congelado en bundle_2026A (22-jul) se bajo con el
    # fetch_qna_labor retirado; desde el 12-oct-2026 el refresco usa
    # qna_labor (niveles -> logs), mismo formato de cache.
    "oecd_qna_labor_margenes.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales (empleo y horas)",
        "puremacro.fetch.qna_labor(panel de margenes): log de emp y hours"),
    "oecd_qna_ag_hogares.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales",
        "DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR (P3/S1M, B1GQ/S1)"),
    "oecd_qna_apertura.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales",
        "DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR (P3,B1GQ,P6,P7)"),
    "oecd_qna_base_fija_Q.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales (PRICE_BASE=Q)",
        "DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR ARG+IDN+IND+MEX+ZAF "
        "PRICE_BASE=Q"),
    "oecd_qna_mex_componentes_VQ.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales (PRICE_BASE=V y Q)",
        "DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR MEX ADJUSTMENT=N "
        "PRICE_BASE=V+Q, componentes del gasto"),
    "oecd_stes_revisiones_mex.csv": (
        "OCDE SDMX - Short-term economic statistics revisions",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "MEX.Q.B1GQ_Q+P3_S1M_Q...."),
    "oecd_qna_dglp17.csv": (
        "OCDE SDMX - Cuentas Nacionales Trimestrales",
        "fetch_qna_expenditure(DGLP_17, desde 1975)"),
    "oecd_lfs_mex_prate_Q.csv": (
        "OCDE SDMX - Fuerza de trabajo",
        "DSD_LFS@DF_IALFS_INDIC MEX.LF+WAP.PS..Y._T.Y_GE15._Z.Q"),
    "oecd_mei_mex_log_ip.csv": (
        "OCDE MEI via puremacro.fetch.oecd_mei",
        "produccion industrial MEX (log)"),
    "epu_usa_mensual.csv": (
        "Baker-Bloom-Davis (policyuncertainty.com) via puremacro.fetch.epu",
        "EPU mensual EUA"),
    "epu_mex_mensual.csv": (
        "Baker-Bloom-Davis (policyuncertainty.com) via puremacro.fetch.epu",
        "EPU mensual Mexico"),
    "jln_macro_usa.csv": (
        "Jurado-Ludvigson-Ng via puremacro.fetch.jln",
        "incertidumbre macro h=1,3,12"),
    "cps_transiciones_mensuales.csv": (
        "FRED (CPS flows y stocks) via puremacro.labor_flows",
        "CPS_FLOW_SERIES + CPS_STOCK_SERIES"),
    "paro_estatal_mensual.csv": (
        "FRED (LAUS) - panel estatal",
        "{ESTADO}UR, 51 estados de STATE_AI_EXPOSURE_2019"),
    "banxico_stance_monthly.csv": (
        "Anuncios de Banxico puntuados (parquet procesado del proyecto)",
        "banxico_stance_monthly.parquet"),
    "wedges_bca_slim.csv": (
        "Contabilidad del ciclo economico del proyecto",
        "wedges_panel_BGP_clean_nu2.csv"),
    # Panel crudo de cunas: es el insumo LOCAL de fig_bca_cunas_gr_covid
    # (figuras_curso.py, PANEL_CUNAS) y de la seccion 3.3 de T01_B. Se copio
    # del repositorio de investigacion el 7-ago-2026, despues de congelar
    # bundle_2026A; se agrego al paquete el 19-ago-2026, asi que ya viaja con
    # el curso.
    "wedges_panel_BGP_clean_nu2.csv": (
        "Contabilidad del ciclo economico del proyecto (panel crudo)",
        "panel BGP limpio, nu=2; origen de wedges_bca_slim.csv y "
        "wedges_bca_curso.csv"),
    "enoe_stocks_monthly.parquet": (
        "ENOE/INEGI procesada (parquet del proyecto)", "stocks mensuales"),
    "enoe_stocks_monthly.csv": (
        "ENOE/INEGI procesada (copia CSV exacta del parquet del proyecto)",
        "stocks mensuales F/I/U/N; la lee T01_C para no exigir pyarrow en tableta"),
    "enoe_transitions_quarterly_observed.parquet": (
        "ENOE/INEGI procesada (parquet del proyecto)",
        "transiciones trimestrales observadas"),
    "a6_aiyagari_egm.npz": (
        "Computo local (puremacro.vfi)", "Aiyagari: politica y distribucion"),
    "a6_aiyagari_ss.npz": (
        "Computo local (puremacro.vfi)", "Aiyagari: estado estacionario"),
    # Insumos de T01_B (cuadernos): panel de contabilidad nacional trimestral
    # de 49 paises y tipos de cambio, congelados el 19-ago-2026 con
    # puremacro.fetch.qna_panel / fetch_xrate_monthly.
    "oecd_qna_panel_nominal.csv": (
        "OCDE QNA via puremacro.fetch.qna_panel (SDMX)",
        "49 paises, 1995Q1+: niveles nominales desestacionalizados y "
        "deflactores implicitos, con desglose por activo y por durabilidad, "
        "los enfoques de produccion y renta, y el bloque laboral (ocupados y "
        "horas, asalariados y cuenta propia) anadido el 21-ago-2026"),
    "oecd_qna_panel_meta.csv": (
        "OCDE QNA via puremacro.fetch.qna_meta",
        "ficha por pais del panel: moneda, base de precios, anio de "
        "referencia, ajuste estacional y cobertura"),
    "oecd_fx_lcu_usd_q.csv": (
        "OCDE DSD_KEI via puremacro.fetch.fetch_xrate_monthly",
        "tipo de cambio nominal trimestral, moneda local por USD"),
    # Insumos de la seccion 4.3 de T01_B: los determinantes estructurales de
    # sigma(c)/sigma(y) salian de un diccionario escrito a mano y ahora salen de
    # dos bases publicas. Congelados el 21-ago-2026.
    "ilo_informalidad.csv": (
        "ILOSTAT via SDMX (ILO,DF_EMP_NIFL_SEX_AGE_RT)",
        "tasa de empleo informal, ambos sexos, 15 y mas, anual; 146 paises"),
    "ilo_informalidad_por_situacion.csv": (
        "ILOSTAT via SDMX (ILO,DF_EMP_NIFL_SEX_STE_RT)",
        "la misma tasa de empleo informal desglosada por situacion en el "
        "empleo -- asalariados, cuenta propia y total--, anual; 146 paises. "
        "Es la que permite unir informalidad y cuenta propia sin contar dos "
        "veces a los cuentapropistas informales. Congelada el 22-ago-2026"),
    "ilo_informalidad_trimestral.csv": (
        "ILOSTAT via SDMX (ILO,DF_EMP_NIFL_SEX_STE_RT, FREQ=Q)",
        "la misma tasa de empleo informal por situacion en el empleo, "
        "TRIMESTRAL; 52 economias. La usa la seccion 3.2 de T01_B para "
        "corregir la participacion del trabajo por cuenta propia e "
        "informalidad trimestre a trimestre, que es lo unico que permite "
        "corregir una tendencia. Congelada el 25-ago-2026"),
    "wb_credito_privado.csv": (
        "Banco Mundial (API v2, indicador FS.AST.PRVT.GD.ZS)",
        "credito interno al sector privado, % del PIB, anual; 229 economias"),
    # Insumos de la seccion 5.3 de T01_B: el desglose por rama del insumo de
    # trabajo, que es lo que permite construir un sector de mercado por resta
    # (fuera agricultura y fuera administracion publica, educacion y sanidad).
    # Congelados el 27-ago-2026.
    "oecd_qna_labor_ramas.csv": (
        "OCDE QNA via puremacro.fetch.qna_labor(activities=True) (SDMX)",
        "cabezas y horas TRIMESTRALES para agricultura (_agri) y para "
        "administracion publica, educacion y sanidad (_public), sin reparar la "
        "base temporal -- el factor lo aplica T01_B 5.1 sobre el total y sus "
        "ramas a la vez; 38 paises"),
    "oecd_ana_actividad.csv": (
        "OCDE ANA via puremacro.fetch.ana_by_activity (SDMX: DF_TABLE6 + "
        "DF_TABLE3_EMPDC)",
        "valor anadido y trabajo por rama, ANUAL, a precios corrientes y del "
        "anio anterior; 46 paises. Existe porque el flujo trimestral devuelve "
        "cero filas para EUA y Japon y el anual si los trae: es la unica "
        "frecuencia en la que los dos se pueden medir con el concepto de los "
        "demas (T01_A 1.4)"),
    # Insumo de la seccion 5.2 de T01_B: la curva de Beveridge se dibujaba con
    # datos simulados y ahora con vacantes y paro observados.
    "beveridge_uv.csv": (
        "Eurostat jvs_q_nace2 + une_rt_m; JOLTS y FRED UNRATE para EUA",
        "tasa de vacantes y tasa de paro trimestrales, desestacionalizadas; "
        "30 paises"),
    # Salidas de T01_B: los cuatro bloques de contabilidad nacional trimestral
    # que escribe su seccion 6 y que leen los cuadernos siguientes. Viajan en el
    # paquete para que T02+ corran sin haber corrido antes T01_B.
    "qna_gasto.csv": (
        "Salida de T01_B seccion 6 (puremacro.fetch.qna_panel)",
        "enfoque del gasto: niveles nominales desestacionalizados y "
        "deflactores implicitos, con desglose por activo y por durabilidad"),
    "qna_renta.csv": (
        "Salida de T01_B seccion 6 (puremacro.fetch.qna_panel, income=True)",
        "enfoque de la renta: remuneracion de asalariados, excedente bruto y "
        "renta mixta, impuestos netos; solo a precios corrientes"),
    "qna_produccion.csv": (
        "Salida de T01_B seccion 6 (puremacro.fetch.qna_panel, output=True)",
        "enfoque de la produccion: valor anadido por rama CIIU Rev.4 e "
        "impuestos netos sobre productos, con sus deflactores"),
    "qna_mercado_laboral.csv": (
        "Salida de T01_B seccion 6 (qna_panel labor=True + Eurostat/JOLTS)",
        "ocupados y horas, asalariados y cuenta propia, horas por semana, "
        "proporcion de cuenta propia, tasas de paro y de vacantes"),
    "qna_meta.csv": (
        "Salida de T01_B seccion 6 (puremacro.fetch.qna_meta)",
        "ficha por pais de los cuatro bloques: moneda, base de precios, anio "
        "de referencia y quien desestacionalizo cada bloque"),
    # El .xlsx original ya viajaba; el CSV es el que leen los cuadernos, porque
    # leer Excel exige openpyxl y en un iPad (Juno) no esta disponible.
    # Insumo de T01_A section 1.3: producto del sector empresarial no agricola,
    # la pareja conceptual de HOANBS. Con las dos se puede medir cuanto cuesta
    # empalmar un denominador del sector empresarial con un numerador de toda
    # la economia, en vez de solo advertirlo.
    # Insumo de T01_A section 5.1 (Okun): la tasa de paro armonizada de la OCDE,
    # trimestral y desestacionalizada, replicada en FRED. La del bloque laboral
    # de T01_B empieza en 2008-2010 porque la limita la serie de VACANTES; esta
    # llega a 1983 y triplica la muestra.
    "oecd_urate_q.csv": (
        "OCDE, tasa de paro armonizada, via FRED (LRHUTTTT<ISO2>Q156S)",
        "34 paises, trimestral desestacionalizada, desde 1983 donde existe"),
    "OUTNFB.csv": (
        "FRED (fredgraph.csv, sin llave de API)",
        "OUTNFB (Nonfarm Business Sector: Real Output)"),
    # Insumo de T01_B seccion 4.1, la parte que corre el contraste de
    # Mankiw-Shapiro sobre TODOS los componentes y no solo sobre el PIB. Ocho
    # archivos, uno por medida, porque el cuaderno lee uno cada vez y suelta el
    # anterior: los ocho juntos son ocho millones de filas y en una tableta no
    # caben a la vez. Recortados a trimestres de referencia desde 1994T4, que
    # es el minimo que el contraste puede ver (`require_observable_first`
    # descarta lo anterior a la primera edicion, y la ventana estacional abre
    # en 1995T1); comprobado contra la descarga entera, no mueve ni un
    # coeficiente. Congelados el 27-ago-2026.
    "oecd_stes_comp_gdp_nom.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.B1GQ_V...; PIB a precios corrientes; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4"),
    "oecd_stes_comp_deflator.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.B1GQ_D...; deflactor implicito del PIB; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4"),
    "oecd_stes_comp_con_real.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.P3_S1M_Q...; consumo final de los hogares; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4; sirve al barrido de "
        "componentes de T01_B 4.1 y a sigma(c)/sigma(y) por edicion de 4.2, que "
        "antes leia un oecd_stes_vintages_cons.csv.gz de solo 31 areas"),
    "oecd_stes_comp_govcon_real.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.P3_S13_Q...; consumo final del gobierno; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4"),
    "oecd_stes_comp_gfcf_real.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.P51G_Q...; formacion bruta de capital fijo; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4"),
    "oecd_stes_comp_exports_real.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.P6_Q...; exportaciones; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4"),
    "oecd_stes_comp_imports_real.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.P7_Q...; importaciones; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4"),
    "oecd_stes_comp_employment.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<areas>.Q.EMP...; empleo; ediciones mensuales 1999-02 a "
        "2026-08, trimestres de referencia desde 1994T4"),
    "philfed_routputMvQd.csv": (
        "Real-Time Data Set, Banco de la Reserva Federal de Filadelfia",
        "vintages de ROUTPUT (PIB real EUA); mismo contenido que el .xlsx"),
    # Insumo de T01_B seccion 4.1: el archivo de revisiones de la OCDE para las
    # 42 areas que cubre, no solo Mexico. Congelado el 23-ago-2026 con
    # puremacro.fetch.vintage_panel. Va comprimido porque son 1.25 millones de
    # filas (23 MB en CSV plano, 3.8 MB en gzip); pandas lo lee por la
    # extension sin ningun paquete extra, asi que sigue corriendo en un iPad.
    "oecd_stes_vintages_gdp.csv.gz": (
        "OCDE SDMX - Short-term economic statistics revisions via "
        "puremacro.fetch.vintage_panel",
        "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS,4.0 "
        "<42 areas>.Q.B1GQ_Q...; ediciones mensuales 1999-02 a 2026-08"),
    # Insumo de T01_B seccion 1.11: las cuentas trimestrales de Espana y Japon
    # empalmadas hacia atras sobre las anadas archivadas, mas la tabla de
    # costuras que es su garantia. Congelado el 23-ago-2026 con
    # puremacro.fetch.qna_long_panel(return_seams=True). Solo precios
    # corrientes: los archivos antiguos no traen deflactores.
    "oecd_qna_largo.csv": (
        "OCDE QNA + anadas nacionales archivadas via "
        "puremacro.fetch.qna_long_panel",
        "ESP 1970Q1+ (oecd / ine_base1995 / ine_base1986) y JPN 1955Q2+ "
        "(oecd / jp_sna93 / jp_sna68); siete columnas de gasto a precios "
        "corrientes, cada una con su columna src_ de procedencia"),
    "oecd_qna_largo_seams.csv": (
        "puremacro.fetch.qna_long_panel(return_seams=True)",
        "una fila por empalme: solape, cociente estimado, su recorrido, la "
        "deriva y si el empalme queda determinado (28 costuras, 9 inestables)"),
}
# Lo que el curso usa pero NO viaja en el paquete: se declara, no se inventa.
_FALTANTES = {
    "beige_book_corpus.csv": (
        "Beige Book (Reserva Federal) via puremacro.narrative",
        "corpus puntuado con bbui",
        "el raspado del Beige Book es el mini-proyecto de A3; la figura "
        "opcional fig_bbui_vs_epu se omite sola si el corpus no esta"),
}


def _ficha(nombre: str) -> tuple[str, str]:
    if nombre in _FICHAS:
        return _FICHAS[nombre]
    sid = Path(nombre).stem
    if nombre.endswith(".csv") and re.fullmatch(r"[A-Z0-9]{3,}", sid):
        if re.fullmatch(r"[A-Z]{2}UR", sid):
            return ("FRED (LAUS, tasa de paro estatal)", sid)
        return ("FRED (fredgraph.csv, sin llave de API)", sid)
    return ("por documentar", Path(nombre).stem)


def _resumen_obs(ruta: Path) -> tuple[str, str]:
    """(ultima observacion, numero de observaciones) de un archivo de datos."""
    import warnings
    with warnings.catch_warnings():
        # formatos de fecha heterogéneos entre proveedores: nos da igual
        warnings.simplefilter("ignore")
        try:
            # pandas descomprime por la extensión, así que un .csv.gz se lee
            # igual; sin esta rama caería al "n/a" del final y viajaría sin
            # ficha de contenido.
            if ruta.suffix == ".csv" or ruta.name.endswith((".csv.gz", ".csv.bz2")):
                df = pd.read_csv(ruta)
            elif ruta.suffix == ".parquet":
                df = pd.read_parquet(ruta).reset_index()
            elif ruta.name == "quarterly_tfp.xlsx":  # Fernald: cabecera doble
                df = pd.read_excel(ruta, sheet_name="quarterly", header=1)
                q = df["date"].astype(str).str.extract(
                    r"(\d{4})[:Qq]+(\d)").dropna()
                return (f"{q.iloc[-1, 0]}Q{q.iloc[-1, 1]}", str(len(q)))
            elif ruta.name == "philfed_routputMvQd.xlsx":  # DATE = '2026:Q1'
                df = pd.read_excel(ruta, sheet_name=0)
                return (str(df["DATE"].iloc[-1]).replace(":", ""), str(len(df)))
            elif ruta.suffix in {".xlsx", ".xls"}:
                df = pd.read_excel(ruta, sheet_name=0)
            elif ruta.suffix == ".npz":
                with np.load(ruta) as z:
                    return ("n/a (cómputo)", f"{len(z.files)} arreglos")
            else:
                return ("n/a", "n/a")
        except Exception:  # noqa: BLE001 — el manifiesto no debe romperse
            return ("ilegible", "ilegible")
        n = str(len(df))
        for col in df.columns:
            if str(col).lower() in {"date", "fecha", "qdate", "time_period",
                                    "observation_date", "datetime"}:
                s = pd.to_datetime(df[col], errors="coerce").dropna()
                if len(s):
                    return (f"{s.max():%Y-%m-%d}", n)
        for col in df.columns[:2]:
            s = pd.to_datetime(df[col], errors="coerce")
            if s.notna().mean() > 0.9:
                return (f"{s.max():%Y-%m-%d}", n)
        return ("sin columna de fecha", n)


_COMPRESION = (".gz", ".bz2", ".xz", ".zip")


def _serie(nombre: str) -> str:
    """Nombre de serie: como el stem, pero sin comerse el .csv de un .csv.gz."""
    q = Path(nombre)
    if q.suffix in _COMPRESION:
        q = Path(q.stem)
    return q.stem


def congelar_datos(nombre: str | None = None, *, verbose: bool = True) -> Path:
    """Escribe data_curso/<nombre>/ con los datos, el manifiesto y el LEEME."""
    destino = DATA / (nombre or BUNDLE_NOMBRE)
    destino.mkdir(parents=True, exist_ok=True)
    hoy = f"{pd.Timestamp.today():%Y-%m-%d}"
    filas = []
    for origen in sorted(DATA.iterdir()):
        if not origen.is_file() or origen.name in _NO_SON_DATOS:
            continue
        copia = destino / origen.name
        shutil.copy2(origen, copia)
        fuente, flujo = _ficha(origen.name)
        ultima, nobs = _resumen_obs(copia)
        filas.append({
            "serie": _serie(origen.name), "archivo": origen.name, "fuente": fuente,
            "dataflow_id": flujo,
            "fecha_descarga": f"{pd.Timestamp(origen.stat().st_mtime, unit='s'):%Y-%m-%d}",
            "ultima_obs": ultima, "n_obs": nobs,
            "sha256": _sha256(copia), "estado": "congelado", "nota": "",
        })
    for archivo, (fuente, flujo, nota) in sorted(_FALTANTES.items()):
        filas.append({
            "serie": _serie(archivo), "archivo": archivo, "fuente": fuente,
            "dataflow_id": flujo, "fecha_descarga": "", "ultima_obs": "",
            "n_obs": "", "sha256": "", "estado": "FALTANTE", "nota": nota,
        })
    man = pd.DataFrame(filas, columns=[
        "serie", "archivo", "fuente", "dataflow_id", "fecha_descarga",
        "ultima_obs", "n_obs", "sha256", "estado", "nota"])
    man.to_csv(destino / MANIFIESTO, index=False)
    vivos = man[man["estado"] == "congelado"]
    inv = "\n".join(
        f"| {f} | {k} |" for f, k in
        vivos["fuente"].value_counts().items())
    faltan = man[man["estado"] == "FALTANTE"]
    lista_faltan = "\n".join(
        f"- `{r.archivo}` — {r.fuente}. {r.nota}" for r in faltan.itertuples()
    ) or "- (ninguno)"
    (destino / "LEEME.md").write_text(
        _LEEME.format(paquete=destino.name, fecha=hoy, n=len(vivos),
                      faltan=len(faltan), inventario=inv,
                      lista_faltantes=lista_faltan),
        encoding="utf-8")
    if verbose:
        print(f"  [paquete] {destino} — {len(man)} filas en {MANIFIESTO}")
    return destino


def verificar_datos(*, verbose: bool = True) -> list[str]:
    """Compara el PAQUETE y data_curso/ contra el manifiesto; devuelve los
    desajustes.

    Son dos comprobaciones distintas y hacen falta las dos:

    1. **Dentro del paquete** (``data_curso/<paquete>/``): cada fila declarada
       ``congelado`` en el manifiesto tiene que estar ahí, con su hash. Esta es
       la que importa para el alumno: lo que viaja es el directorio del
       paquete, no ``data_curso/``. Antes solo se miraba la copia de trabajo,
       así que un archivo declarado en el manifiesto pero AUSENTE del paquete
       (típico: se copió un dato a ``data_curso/`` después de congelar) pasaba
       la verificación en la máquina del profesor y reventaba en la del alumno.
    2. **En la copia de trabajo** (``data_curso/``): que exista y que su hash
       siga siendo el congelado. Si falta pero el paquete lo trae bien, no es
       un desajuste: ``sincronizar_datos()`` lo restaura solo; se avisa y ya.

    Se avisa además de los archivos que están en el paquete pero NO en el
    manifiesto (viajan sin ficha), que es el error simétrico.
    """
    bundle = DATA / BUNDLE_NOMBRE
    man = bundle / MANIFIESTO
    if not man.exists():
        raise FileNotFoundError(f"sin manifiesto en {man}")
    problemas: list[str] = []
    avisos: list[str] = []
    declarados: set[str] = set()
    n_filas = n_congelados = 0
    for _, fila in pd.read_csv(man).iterrows():
        archivo = str(fila["archivo"])
        declarados.add(archivo)
        n_filas += 1
        if str(fila["estado"]) != "congelado":
            # FALTANTE: declarado a propósito, no viaja. Que ESTÉ en el
            # paquete no rompe nada, pero delata un manifiesto desfasado
            # (el LEEME lo anuncia como ausente y no lo está).
            if (bundle / archivo).exists():
                avisos.append(f"{archivo} está declarado FALTANTE pero SÍ "
                              "viaja en el paquete: vuelva a congelar o "
                              "corrija _FALTANTES")
            continue
        n_congelados += 1
        # 1. dentro del paquete — lo que de verdad se distribuye
        en_paquete = bundle / archivo
        paquete_ok = False
        if not en_paquete.exists():
            problemas.append(
                f"falta EN EL PAQUETE {BUNDLE_NOMBRE}/{archivo} "
                "(declarado en el manifiesto; hay que volver a congelar)")
        elif _sha256(en_paquete) != str(fila["sha256"]):
            problemas.append(
                f"hash distinto EN EL PAQUETE {BUNDLE_NOMBRE}/{archivo}")
        else:
            paquete_ok = True
        # 2. copia de trabajo
        ruta = DATA / archivo
        if not ruta.exists():
            if paquete_ok:
                avisos.append(f"{archivo} aún no materializado en data_curso/ "
                              "(sincronizar_datos() lo restaura)")
            else:
                problemas.append(f"falta {archivo} en data_curso/")
        elif _sha256(ruta) != str(fila["sha256"]):
            problemas.append(f"hash distinto en data_curso/{archivo}")
    # 3. el error simétrico: archivos que viajan en el paquete sin ficha
    for origen in sorted(bundle.iterdir()):
        if origen.is_file() and origen.name not in _NO_SON_DATOS \
                and origen.name not in declarados:
            problemas.append(f"{BUNDLE_NOMBRE}/{origen.name} viaja en el "
                             "paquete pero no está en el manifiesto")
    # 4. datos de trabajo que aún no se han congelado: la figura los lee aquí
    #    pero el alumno no los va a tener. Aviso, no desajuste: la decisión de
    #    distribuirlos (congelar) o no (_FALTANTES/_NO_SON_DATOS) es del curso.
    for origen in sorted(DATA.iterdir()):
        if origen.is_file() and origen.name not in _NO_SON_DATOS \
                and origen.name not in declarados:
            avisos.append(f"{origen.name} está en data_curso/ pero no en el "
                          "manifiesto: NO viaja en el paquete (falta congelar, "
                          "o declararlo en _FALTANTES)")
    if verbose:
        alcance = (f"{n_congelados} congelado(s) de {n_filas} fila(s) del "
                   f"manifiesto ({n_filas - n_congelados} declarada(s) "
                   "FALTANTE, que a propósito no viajan)")
        if problemas:
            print(f"  [verificacion] {BUNDLE_NOMBRE}: {len(problemas)} "
                  f"desajuste(s) sobre {alcance}")
            for p in problemas:
                print(f"    - {p}")
        else:
            print(f"  [verificacion] {BUNDLE_NOMBRE}: todo cuadra — "
                  f"{alcance}; los congelados están en el paquete y con el "
                  "hash declarado")
        for a in avisos:
            print(f"    · {a}")
    return problemas


_LEEME = """# Paquete de datos congelado `{paquete}`

Congelado el {fecha}. {n} archivos de datos; {faltan} declarado(s) como
FALTANTE en `manifest.csv`.

## Política del curso

**El paquete es la fuente por omisión durante todo el semestre.** Las figuras,
los laboratorios y las claves de calificación se construyen contra estos
archivos y contra ningún otro. `figuras_curso.py` arranca en modo congelado:
materializa el paquete en `data_curso/` y **cierra la salida a la red**. Un
intento de descarga en ese modo levanta `RedCerrada` con el nombre del archivo
que faltaba — falla ruidosamente, nunca en silencio a mitad de la sesión.

**La descarga en vivo es un ejercicio opcional, no el camino normal.** Se pide
a mano:

```
python3 figuras_curso.py --vivo            # permite la red; usa lo cacheado
python3 figuras_curso.py --vivo --refresh  # vuelve a descargar todo
MAV_DATOS=vivo python3 cualquier_script.py # misma bandera por entorno
```

En modo vivo el paquete no se materializa ni se restaura: el archivo que baja
de FRED o de la OCDE queda tal cual en `data_curso/`. Ese contraste es la
lección: comparar la serie recién bajada contra la congelada muestra que el
PIB de 2008Q4, la PTF de Fernald o el paro de la OCDE **cambian de valor
después de publicados**. La siguiente corrida en modo congelado revierte
`data_curso/` al paquete y lo anuncia con `[revertido al paquete]`, así que
nadie califica contra un vintage accidental.

## Qué hay dentro

`manifest.csv` — una fila por archivo con: `serie`, `archivo`, `fuente`,
`dataflow_id`, `fecha_descarga`, `ultima_obs`, `n_obs`, `sha256`, `estado`,
`nota`. `estado = FALTANTE` marca lo que el curso usa pero el paquete no trae,
con la razón en `nota`.

| Fuente | Archivos |
|---|---|
{inventario}

Declarado FALTANTE:

{lista_faltantes}

Comprobar que `data_curso/` sigue igual al manifiesto:

```
python3 figuras_curso.py --verificar-datos
```

## Alcance del candado

El candado de red vive dentro de `figuras_curso.py`: cubre todo proceso que
importe ese módulo, incluidas las descargas que `puremacro.fetch` hace por
debajo con `urllib` o con `requests`. **No** cubre el código que las alumnas
escriben en su propio cuaderno: ahí `fetch.fetch_fred(...)` sigue saliendo a la
red. Para un laboratorio cronometrado, repartir los CSV de este paquete junto
al enunciado y leerlos con `pd.read_csv` es el camino robusto; la llamada en
vivo es la variante de casa.

El curso se trabaja con una instalación **local**: Python con `puremacro`
instalado en la máquina de cada quien (y MATLAB/Dynare local para los mazos que
lo pidan). No hay vía soportada desde el navegador.

## Refrescar el paquete el próximo semestre

Un solo comando: baja todo en vivo, regenera las figuras con lo recién bajado
y escribe el paquete nuevo con su manifiesto y este LEEME.

```
python3 figuras_curso.py --congelar-datos bundle_2027A
```

Después, apuntar el curso al paquete nuevo con `MAV_BUNDLE=bundle_2027A` (o
cambiar `BUNDLE_NOMBRE` en `figuras_curso.py`) y conservar el paquete viejo:
dos paquetes lado a lado son el material del ejercicio de revisiones.
"""


# ---------------------------------------------------------------------------
# Estilo: el mismo módulo que los cuadernos (notebooks/_nbstyle.py)
# ---------------------------------------------------------------------------
# Las figuras de los mazos se dibujan con la tarjeta ``papel`` (blanco, tinta
# #141414) y el perfil ``lamina``: tipos de 8,5 pt y tamaño de ranura
# (``_nbstyle.LAMINA``), de modo que incluidas a ``width=\linewidth`` en su
# columna de beamer conservan el cuerpo de letra del mazo.  Los tokens son
# los de los cuadernos —grises por fracción de tinta, guiones por serie— así
# que una figura del mazo y la del cuaderno hablan el mismo idioma.
if str(BASE / "notebooks") not in sys.path:
    sys.path.insert(0, str(BASE / "notebooks"))
import _nbstyle
_nbstyle.apply_style("papel", perfil="lamina")
from _nbstyle import (
    UNIVERSAL_COLORS, COLOR_NAMES, SEMANTIC_COLORS,
    TINTA, TEXTO, NOTA, REJILLA, SPINE, FONDO,
    RECESION, RECESION_HEX, RECESION_ALPHA,
    BANDA, BANDA_HEX, BANDA_ALPHA, BANDA_BORDE, FLECHA,
    S1, S2, S3, S4, S5, S6, ESCALERA,
    BARRA_COLORES, BARRA_GRIS, BARRA_HATCH,
    EPISODIO_MARCA, EPISODIO_COLORES, EPISODIO_GRIS,
    LAMINA, etiquetar, etiquetar_barras, tono, gris,
)


def setup_style() -> None:
    _nbstyle.apply_style("papel", perfil="lamina")



def guardar(fig: plt.Figure, nombre: str, *alias: str) -> Path:
    """Escribe la figura, de forma **reproducible byte a byte**.

    El backend PDF de matplotlib estampa un ``CreationDate``, así que dos
    corridas idénticas producían archivos con hash distinto y no había manera
    de contestar «¿cambió algo?» sin abrirlos. ``CreationDate: None`` lo
    suprime, de modo que `graphs/` se puede verificar con sha256 igual que
    `data_curso/`: si el hash no se movió, el dibujo tampoco.

    ``alias`` guarda la misma figura con otros nombres. Existe porque dos
    mazos citan una misma figura con nombres distintos, y la copia se hacía
    con un ``fig.savefig`` suelto que se saltaba justamente el ``metadata`` de
    arriba — con lo que el alias era el único PDF del repositorio que no se
    reproducía byte a byte.
    """
    GRAPHS.mkdir(exist_ok=True)
    out = GRAPHS / nombre
    for destino in (out, *(GRAPHS / a for a in alias)):
        meta = {"CreationDate": None} if destino.suffix.lower() == ".pdf" else None
        fig.savefig(destino, bbox_inches="tight", metadata=meta)
        print(f"  [ok] {destino.name}" + (" (alias)" if destino != out else ""))
    plt.close(fig)
    return out


def menos(texto: str) -> str:
    """Signo menos tipográfico en cifras para títulos/anotaciones:
    '-1.5' → '−1.5' (el guion ASCII se ve corto y pobre en la figura)."""
    return texto.replace("-", "−")


def detalle_muestra(codes, ns) -> str:
    """«COL con n=60; CHL, ITA, NLD y TUR con n=96; los demás n=100».

    Las notas al pie declaraban la ventana NOMINAL (p. ej. 1995Q1–2019Q4)
    nombrando una sola excepción, cuando en el cache hay varias. Esta
    función escribe la muestra EFECTIVA a partir de la propia columna ``n``
    del DataFrame que dibuja la figura, para que no vuelva a desfasarse.
    """
    s = pd.Series(list(ns), index=list(codes), dtype=float).astype(int)
    moda = int(s.mode().iloc[0])
    partes = []
    otras = s[s != moda]
    for nn, g in otras.groupby(otras):
        cs = sorted(g.index)
        lista = (cs[0] if len(cs) == 1
                 else ", ".join(cs[:-1]) + " y " + cs[-1])
        partes.append(f"{lista} con n={nn}")
    partes.append(f"los demás n={moda}")
    return "; ".join(partes)


def titular(ax: plt.Axes, mensaje: str, subtitulo: str | None = None,
            *, pad: float | None = None) -> None:
    """Título = EL MENSAJE (una afirmación); lo técnico, en subtítulo pequeño."""
    if subtitulo is None:
        ax.set_title(mensaje, color=TINTA)
        return
    if pad is None:
        pad = 10 + 13 * (subtitulo.count("\n") + 1)
    ax.set_title(mensaje, color=TINTA, pad=pad)
    # El subtítulo toma el tamaño del perfil (8,5 pt en lámina), como
    # etiqueta_directa: ningún ayudante fija su propio cuerpo.
    ax.annotate(subtitulo, xy=(0.5, 1.0), xycoords="axes fraction",
                xytext=(0, 6), textcoords="offset points",
                fontsize=plt.rcParams["legend.fontsize"],
                color=TINTA, ha="center", va="bottom", annotation_clip=False)



def etiqueta_directa(ax: plt.Axes, x, y, texto: str, *, dx: float = 8,
                     dy: float = 0, fontsize: float | None = None, ha: str = "left",
                     va: str = "center") -> None:
    """Etiqueta directa (en tinta) al final de una línea — preferida a la
    leyenda con 1–2 series. El tamaño es el del perfil (8,5 pt en lámina)."""
    if fontsize is None:
        fontsize = plt.rcParams["legend.fontsize"]
    ax.annotate(texto, xy=(x, y), xytext=(dx, dy),
                textcoords="offset points", color=TINTA, fontsize=fontsize,
                ha=ha, va=va)


def anotar_celdas(ax: plt.Axes, M: np.ndarray, *, cmap: str = "mav_seq",
                  vmin: float = -1.0, vmax: float = 1.0,
                  fontsize: float = 6.0) -> None:
    """Valores anotados en un heatmap ≤12×12; tinta o tarjeta según la
    luminancia del fondo de cada celda (mapa ``mav_seq`` de la tarjeta)."""
    n, m = M.shape
    if max(n, m) > 12:
        return
    mapa = plt.get_cmap(cmap)
    for i in range(n):
        for j in range(m):
            v = float(M[i, j])
            r, g, b, _ = mapa((v - vmin) / (vmax - vmin))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            if v >= 0.995:
                s = "1"
            elif abs(v) < 0.005:
                s = ".00"          # «−.00» no existe: un cero es un cero
            else:
                s = menos(f"{v:.2f}".replace("0.", ".", 1))
            # El signo menos tipográfico es ancho: con él la cifra ocupa
            # cuatro caracteres y en una celda de 0.2 in las vecinas se
            # tocan, así que las negativas bajan medio punto.
            fs = fontsize if len(s) <= 3 else fontsize - 0.7
            ax.text(j, i, s, ha="center", va="center", fontsize=fs,
                    color=FONDO if lum < 0.5 else TINTA)



# ---------------------------------------------------------------------------
# Descarga con cache CSV (todo lo bajado queda en data_curso/)
# ---------------------------------------------------------------------------
# El cache en CSV se escribió en su día pensando también en un cliente sin
# CORS; hoy su única razón de ser es la del curso: que una corrida en modo
# congelado no toque la red. El curso se ejecuta LOCALMENTE, no en navegador.
# FRED cuelga la conexión si el User-Agent imita a Chrome (protección
# anti-bots); con un UA genérico responde al instante. No "mejorar" esto.
_UA = {"User-Agent": "Mozilla/5.0"}


def _http_get(url: str, *, timeout: float = 30.0, tries: int = 3,
              backoff: float = 10.0) -> bytes:
    last: Exception | None = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=_UA)
            raw = urllib.request.urlopen(req, timeout=timeout).read()
            if raw:
                return raw
            last = RuntimeError(f"respuesta vacía: {url}")
        except RedCerrada:
            raise  # modo congelado: no tiene sentido reintentar
        except Exception as exc:  # noqa: BLE001 — reintentamos todo
            last = exc
        if k < tries - 1:
            time.sleep(backoff * (k + 1))
    raise RuntimeError(f"descarga fallida tras {tries} intentos: {url}") from last


def fred_series(series_id: str, *, refresh: bool = False) -> pd.Series:
    """Serie FRED (fredgraph.csv, sin API key) cacheada en data_curso/{ID}.csv.

    La ruta se resuelve con ruta_dato(): el paquete congelado primero, la red
    solo si se abrió explícitamente."""
    cache = ruta_dato(f"{series_id}.csv")
    if not cache.exists() or refresh:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        cache.write_bytes(_http_get(url))
        print(f"  [descargado] {cache.name}")
    df = pd.read_csv(cache)
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    s = pd.to_numeric(df.set_index(date_col)[val_col], errors="coerce")
    s.name = series_id
    return s.dropna()


# --- ALFRED: primeras publicaciones del crecimiento del PIB -----------------
# Fechas de la estimación "advance" de la BEA (vintage ALFRED) por trimestre.
_ADVANCE_VINTAGES = {
    "2007Q1": "2007-04-27", "2007Q2": "2007-07-27",
    "2007Q3": "2007-10-31", "2007Q4": "2008-01-30",
    "2008Q1": "2008-04-30", "2008Q2": "2008-07-31",
    "2008Q3": "2008-10-30", "2008Q4": "2009-01-30",
    "2009Q1": "2009-04-29", "2009Q2": "2009-07-31",
    "2009Q3": "2009-10-29", "2009Q4": "2010-01-29",
    "2010Q1": "2010-04-30", "2010Q2": "2010-07-30",
    "2010Q3": "2010-10-29", "2010Q4": "2011-01-28",
}
# Último recurso si ALFRED y la Philadelphia Fed fallan a la vez: primeras
# publicaciones documentadas (notas de prensa de la BEA / Philadelphia Fed
# Real-Time Data Set). Si se usan, la consola lo anuncia.
_FIRST_RELEASE_DOCUMENTADO = {
    "2007Q1": 1.3, "2007Q2": 3.4, "2007Q3": 3.9, "2007Q4": 0.6,
    "2008Q1": 0.6, "2008Q2": 1.9, "2008Q3": -0.3, "2008Q4": -3.8,
    "2009Q1": -6.1, "2009Q2": -1.0, "2009Q3": 3.5, "2009Q4": 5.7,
    "2010Q1": 3.2, "2010Q2": 2.4, "2010Q3": 2.0, "2010Q4": 3.2,
}
_ALFRED_SERIES = "A191RL1Q225SBEA"  # crecimiento SAAR del PIB real (BEA)
_PHILFED_URL = ("https://www.philadelphiafed.org/-/media/frbp/assets/"
                "surveys-and-data/real-time-data/data-files/xlsx/"
                "routputmvqd.xlsx")


def _alfred_vintage_value(quarter: str, vintage: str) -> float | None:
    """Valor de `quarter` en la serie ALFRED según el vintage `vintage`.

    Falla rápido: el endpoint alfredgraph responde con CSV vacío cuando su
    protección anti-bots está activa; en ese caso devolvemos None y el
    llamador salta a la Philadelphia Fed.
    """
    obs_date = pd.Period(quarter, freq="Q").to_timestamp(how="start")
    base = pd.Timestamp(vintage)
    for offset in (0, 1):
        vd = (base + pd.Timedelta(days=offset)).date().isoformat()
        url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv"
               f"?id={_ALFRED_SERIES}&vintage_date={vd}")
        try:
            raw = _http_get(url, timeout=20.0, tries=1)
            df = pd.read_csv(io.BytesIO(raw))
        except Exception:  # noqa: BLE001
            continue
        if df.shape[1] < 2 or df.empty:
            continue
        df[df.columns[0]] = pd.to_datetime(df[df.columns[0]])
        df = df.set_index(df.columns[0])
        col = df.columns[0]
        if obs_date in df.index:
            val = pd.to_numeric(df.loc[obs_date, col], errors="coerce")
            if pd.notna(val):
                return float(val)
        time.sleep(2.0)
    return None


def _fix_xlsx_coreprops(path_in: Path, path_out: Path) -> None:
    """Quita dcterms:created/modified de docProps/core.xml (bug de openpyxl
    con los xlsx de la Philadelphia Fed, cuyo campo es date y no datetime)."""
    with zipfile.ZipFile(path_in) as zin, \
            zipfile.ZipFile(path_out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/core.xml":
                data = re.sub(
                    rb"<dcterms:(created|modified)[^>]*>[^<]*</dcterms:\1>",
                    b"", data)
            zout.writestr(item, data)


def _philfed_first_releases(*, refresh: bool = False) -> dict[str, float]:
    """Primeras publicaciones desde el Real-Time Data Set (ROUTPUT, vintages
    mensuales) de la Philadelphia Fed. Cachea el xlsx en data_curso/.

    Para el trimestre t: primer vintage (columna, en orden cronológico) que
    contiene t; crecimiento SAAR = ((x_t/x_{t-1})^4 − 1)·100 dentro de ese
    vintage. Reproduce la estimación "advance" de la BEA al décimo.
    """
    DATA.mkdir(exist_ok=True)
    xlsx = DATA / "philfed_routputMvQd.xlsx"
    if not xlsx.exists() or refresh:
        raw = _http_get(_PHILFED_URL, timeout=60.0)
        tmp = xlsx.with_suffix(".tmp")
        tmp.write_bytes(raw)
        _fix_xlsx_coreprops(tmp, xlsx)
        tmp.unlink()
        print(f"  [descargado] {xlsx.name}")
    df = pd.read_excel(xlsx, sheet_name=0)
    df = df[df["DATE"].astype(str).str.match(r"^\d{4}:Q[1-4]$", na=False)]
    df = df.set_index("DATE")
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out: dict[str, float] = {}
    for q in _ADVANCE_VINTAGES:
        per = pd.Period(q, freq="Q")
        lbl = f"{per.year}:Q{per.quarter}"
        prev = per - 1
        lbl_prev = f"{prev.year}:Q{prev.quarter}"
        for c in df.columns:  # las columnas ya vienen en orden cronológico
            v, vp = df.at[lbl, c], df.at[lbl_prev, c]
            if pd.notna(v) and pd.notna(vp):
                out[q] = float(((v / vp) ** 4 - 1.0) * 100.0)
                break
    return out


def primeras_publicaciones_pib(*, refresh: bool = False) -> pd.DataFrame:
    """Primer dato publicado del crecimiento SAAR por trimestre, 2007–2010.

    Cachea en data_curso/alfred_pib_primeras_publicaciones.csv con columnas
    ``quarter, vintage_date, first_release, fuente`` (fuente = ALFRED,
    PhilFed o Documentado). Orden de fuentes: vintages ALFRED; si ALFRED no
    responde (corta tras 3 trimestres seguidos fallidos), el Real-Time Data
    Set de la Philadelphia Fed; en último término, valores documentados.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "alfred_pib_primeras_publicaciones.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)

    valores: dict[str, tuple[float, str]] = {}
    # Sonda única: si ALFRED no responde a la primera (su protección
    # anti-bots deja conexiones colgadas), saltar directo a la
    # Philadelphia Fed en vez de agotar 16 timeouts.
    primera_q = next(iter(_ADVANCE_VINTAGES))
    sonda = _alfred_vintage_value(primera_q, _ADVANCE_VINTAGES[primera_q])
    if sonda is None:
        print("  [aviso] ALFRED no responde (sonda fallida)")
    else:
        valores[primera_q] = (sonda, "ALFRED")
        fallos_seguidos = 0
        for q, vd in _ADVANCE_VINTAGES.items():
            if q in valores:
                continue
            if fallos_seguidos >= 3:
                break  # ALFRED empezó a bloquear: no insistir
            time.sleep(3.0)  # cortesía con el endpoint
            val = _alfred_vintage_value(q, vd)
            if val is None:
                fallos_seguidos += 1
            else:
                fallos_seguidos = 0
                valores[q] = (val, "ALFRED")

    faltan = [q for q in _ADVANCE_VINTAGES if q not in valores]
    if faltan:
        print(f"  [aviso] ALFRED no respondió para {len(faltan)} trimestres; "
              "uso el Real-Time Data Set de la Philadelphia Fed")
        try:
            phil = _philfed_first_releases(refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            print(f"  [aviso] Philadelphia Fed también falló ({exc}); "
                  "uso valores documentados")
            phil = {}
        for q in faltan:
            if q in phil:
                valores[q] = (phil[q], "PhilFed")
            else:
                valores[q] = (_FIRST_RELEASE_DOCUMENTADO[q], "Documentado")

    df = pd.DataFrame(
        [{"quarter": q, "vintage_date": _ADVANCE_VINTAGES[q],
          "first_release": valores[q][0], "fuente": valores[q][1]}
         for q in _ADVANCE_VINTAGES])
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name} "
          f"(fuentes: {sorted(df['fuente'].unique())})")
    return df


# --- Fernald (FRBSF) --------------------------------------------------------
def fernald_tfp(*, refresh: bool = False) -> pd.DataFrame:
    """Workbook FRBSF quarterly_tfp.xlsx → DataFrame (date, dtfp, dtfp_util).

    Cachea el xlsx y un CSV limpio en data_curso/.
    """
    DATA.mkdir(exist_ok=True)
    xlsx = DATA / "quarterly_tfp.xlsx"
    csv = DATA / "fernald_tfp.csv"
    if csv.exists() and not refresh:
        df = pd.read_csv(csv)
        df["date"] = pd.to_datetime(df["date"])
        return df
    if not xlsx.exists() or refresh:
        url = "https://www.frbsf.org/wp-content/uploads/quarterly_tfp.xlsx"
        xlsx.write_bytes(_http_get(url))
        print(f"  [descargado] {xlsx.name}")
    raw = pd.read_excel(xlsx, sheet_name="quarterly", header=1)
    raw = raw[raw["date"].astype(str).str.match(r"^\d{4}:Q[1-4]$", na=False)].copy()
    per = pd.PeriodIndex(raw["date"].str.replace(":", "", regex=False), freq="Q")
    out = pd.DataFrame({
        "date": per.to_timestamp(how="start"),
        "dtfp": pd.to_numeric(raw["dtfp"], errors="coerce"),
        "dtfp_util": pd.to_numeric(raw["dtfp_util"], errors="coerce"),
    }).dropna(subset=["dtfp", "dtfp_util"], how="all").reset_index(drop=True)
    out.to_csv(csv, index=False)
    return out


# --- Galí (1999): snapshot local de puremacro ------------------------------
def datos_gali(*, refresh: bool = False) -> pd.DataFrame:
    """gali1999.csv → columnas dprod, dh (receta de examples/gali_1999_hours.py)."""
    DATA.mkdir(exist_ok=True)
    cache = DATA / "gali1999.csv"
    if not cache.exists() or refresh:
        shutil.copy(GALI_CSV_SRC, cache)
        print(f"  [copiado] {cache.name} (snapshot puremacro)")
    d = pd.read_csv(cache)
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()
    dprod = 100.0 * np.log(d["ophnfb"]).diff()
    h = 100.0 * np.log(d["hoanbs"] / d["cnp16ov"])
    h = h - h.mean()
    return pd.concat({"dprod": dprod, "dh": h.diff()}, axis=1).dropna()


# --- OCDE QNA: participaciones de Kaldor (MEX/USA/KOR) ----------------------
def qna_kaldor(*, refresh: bool = False) -> pd.DataFrame:
    """Panel largo (code, date, variable, value, price_base) en log-niveles.

    USA/KOR vía fetch_qna_expenditure (PRICE_BASE=L, volúmenes encadenados en
    log). MEX no publica PRICE_BASE=L en ese dataflow: se toma PRICE_BASE=Q
    (volúmenes encadenados a precios del año previo) vía sdmx_get y se guarda
    también en log para mantener la convención.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "oecd_qna_kaldor.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    from puremacro.fetch._oecd_sdmx import get_sdmx_csv
    from puremacro.fetch.oecd_qna_expenditure import fetch_qna_expenditure

    parts = []
    usk = fetch_qna_expenditure(["USA", "KOR"], start_period="1995")
    if usk.empty:
        raise RuntimeError("fetch_qna_expenditure devolvió vacío para USA/KOR")
    usk = usk[usk["variable"].isin(
        ["log_gdp_real", "log_con_real", "log_gfcf_real"])].copy()
    usk["price_base"] = "L"
    parts.append(usk[["code", "date", "variable", "value", "price_base"]])

    raw = get_sdmx_csv(
        "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR,",
        "Q..MEX.S1..........", "1995")
    trans_a_var = {"B1GQ": "log_gdp_real", "P3": "log_con_real",
                   "P51G": "log_gfcf_real"}
    mex = raw[(raw["TRANSACTION"].isin(trans_a_var))
              & (raw["PRICE_BASE"] == "Q")
              & (raw["UNIT_MEASURE"] == "XDC")
              & (raw["ADJUSTMENT"] == "Y")].copy()
    if mex.empty:
        raise RuntimeError("sin datos QNA para MEX (PRICE_BASE=Q, ADJUSTMENT=Y)")
    mex["variable"] = mex["TRANSACTION"].map(trans_a_var)
    mex["date"] = pd.PeriodIndex(mex["TIME_PERIOD"].astype(str),
                                 freq="Q").to_timestamp(how="start")
    mex["value"] = np.log(pd.to_numeric(mex["OBS_VALUE"], errors="coerce"))
    mex["code"] = "MEX"
    mex["price_base"] = "Q"
    parts.append(mex[["code", "date", "variable", "value", "price_base"]])

    df = pd.concat(parts, ignore_index=True).dropna(subset=["value"])
    df = df.sort_values(["code", "variable", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [descargado] {cache.name}")
    return df


# --- EU-KLEMS: labor share crudo -------------------------------------------
def klems_labor_share(*, refresh: bool = False) -> pd.DataFrame:
    """comp_total/va por (code, year) desde el cache local de EU-KLEMS 2023."""
    DATA.mkdir(exist_ok=True)
    cache = DATA / "klems_labor_share.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)
    if not (KLEMS_CACHE / "national_accounts.csv").exists():
        raise RuntimeError(f"sin cache local de EU-KLEMS en {KLEMS_CACHE} "
                           "(no se descarga EU-KLEMS completo)")
    from puremacro.klems import load_klems_panel
    panel = load_klems_panel(KLEMS_CACHE,
                             codes=["USA", "DEU", "ESP", "FRA", "ITA", "JPN"],
                             industry="TOT")
    if panel.empty:
        raise RuntimeError("load_klems_panel devolvió vacío")
    out = panel[["code", "year", "comp_total", "va"]].copy()
    out["labor_share"] = out["comp_total"] / out["va"]
    out = out[(out["year"] >= 1995) & (out["year"] <= 2020)]
    out.to_csv(cache, index=False)
    print(f"  [derivado] {cache.name} (cache local EU-KLEMS)")
    return out


# ranura: media  usos: Slides01mav.tex (marco 2, «El PIB que ves hoy no es el PIB que verás mañana»)
def fig_alfred_pib(refresh: bool = False) -> None:
    """1. El PIB en tiempo real: primera publicación vs serie vigente.

    Dibujo a ranura «media»: dos series nombradas con una flecha desde la
    zona libre (los dos trazos se cruzan todo el tiempo y no hay dónde
    escribir junto a la línea), y la brecha de 2008Q4 anotada en NOTA. Sin
    título ni nota de fuente: van en la lámina.
    """
    fr = primeras_publicaciones_pib(refresh=refresh)
    vigente = fred_series(_ALFRED_SERIES, refresh=refresh)

    q_idx = pd.PeriodIndex(fr["quarter"], freq="Q").to_timestamp(how="start")
    primeras = pd.Series(fr["first_release"].to_numpy(), index=q_idx)
    vig = vigente.loc["2007-01-01":"2010-12-31"]

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
    # Identidad B&N: vigente = S1 con punto lleno; primera publicación = S2
    # con punto hueco (línea Y marcador distinguen, no el gris).
    ax.plot(vig.index, vig.values, marker="o", ms=3.0, zorder=4,
            **{**S1, "linewidth": 1.4})
    ax.plot(primeras.index, primeras.values, marker="o", ms=3.4,
            mfc=FONDO, mew=1.0, zorder=4, **{**S2, "linewidth": 1.4})

    # Nombres con flecha desde las esquinas libres: arriba a la izquierda
    # (2007, cuando la primera cifra iba por encima) y abajo a la derecha
    # (2009Q1, cuando la vigente iba por encima).
    T = pd.Timestamp
    ax.annotate("Primera publicación", xy=(T("2007-07-01"),
                                          float(primeras.loc[T("2007-07-01")])),
                xytext=(T("2007-01-15"), 5.9), ha="left", va="center",
                color=TEXTO, arrowprops={**FLECHA, "shrinkB": 3})
    ax.annotate("Serie vigente hoy", xy=(T("2009-01-01"),
                                        float(vig.loc[T("2009-01-01")])),
                xytext=(T("2009-07-01"), -5.0), ha="left", va="center",
                color=TEXTO, arrowprops={**FLECHA, "shrinkB": 3})

    # Resaltar 2008Q4: la brecha entre la primera cifra y la vigente.
    q4 = T("2008-10-01")
    v_first = float(primeras.loc[q4])
    v_now = float(vig.loc[q4])
    ax.plot([q4, q4], [v_first, v_now], color=SPINE, lw=0.9, ls=":",
            zorder=3)
    # La nota va en tres renglones cortos: en dos, el segundo llegaba hasta
    # 2008.9 y el trazo que sube de −8.5 a −4.4 en 2009Q1 tachaba el «8».
    ax.annotate(
        menos(f"2008Q4:\n{v_first:+.1f}%\n→ {v_now:+.1f}%"),
        xy=(q4, (v_first + v_now) / 2), xytext=(T("2006-12-20"), -7.2),
        ha="left", va="center", color=NOTA,
        arrowprops={**FLECHA, "shrinkB": 2})

    ax.set_ylabel("% anualizado (SAAR)")
    ax.set_xlim(T("2006-12-01"), T("2011-02-01"))
    ax.set_ylim(-10.2, 7.2)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(1))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    guardar(fig, "fig_alfred_pib_2008q4.pdf")



_MS_VINTAGES = "oecd_stes_vintages_gdp.csv.gz"
#: Lo que T01_B §4.1 afirma de este archivo, escrito aquí como guardia. El
#: cribado —qué ediciones llegan sin desestacionalizar— vive en puremacro
#: (`seasonal_signature`), así que de él no hay dos copias. El TRATAMIENTO vive
#: en el cuaderno y a la vista, porque la decisión que encapsula es justo lo
#: que la sección enseña, y aquí está replicado literalmente. Estas cifras son
#: las que el cuaderno imprime y las que el mazo A1 escribe con letra: si
#: alguna deja de cumplirse, la diapositiva y el cuaderno han dejado de
#: calcular el mismo objeto, y lo que hay que arreglar es eso, no la guardia.
_MS_EDICIONES = 11_503       # ediciones (área x edición) que trae el archivo
_MS_MARCADAS = 501           # de ellas, las que llegan sin desestacionalizar
_MS_AREAS_MARCADAS = 12
_MS_AGREGADOS = {"EA20"}     # la zona euro no es un país (T01_B §1.1)
#: Los cinco coeficientes que el mazo A1 lleva tecleados en una tabla.
_MS_TABLA_A1 = {"USA": -0.097, "ESP": -0.040, "DEU": -0.050,
                "GBR": +0.020, "MEX": +0.045}


def _ms_panel_vintages():
    """(panel desestacionalizado, n de ediciones que llegaban en bruto).

    Mismo TRATAMIENTO que T01_B §4.1, no solo el mismo cribado. El archivo de
    la OCDE no declara el ajuste estacional en ninguna dimensión y para doce
    áreas las ediciones tempranas traen la serie en bruto: sin corregirlas,
    Suecia y Turquía dan beta ~ -0.96, que es un factor estacional y no error
    de medición. El cuaderno dejó de TIRAR esas 501 ediciones —tirarlas pierde
    53 pares (área, trimestre) y, peor, convierte el «preliminar» de otros 110
    en una estimación que la oficina llevaba años publicando— y desestacionaliza
    las 11.503 con un mismo filtro: a cada edición se le restan sus propias
    cuatro medias trimestrales de crecimiento, centradas. No mira hacia
    adelante, es invariante a los cambios de base, y donde la oficina ya hizo
    el trabajo mueve el coeficiente en la tercera cifra decimal.

    El cribado es `puremacro.fetch.realtime.seasonal_signature`, el mismo que
    llama el cuaderno; el filtro es la traducción literal de
    `desestacionalizar_ediciones` de T01_B §4.1, que es local al cuaderno a
    propósito. Los `assert` del final y los de
    `fig_mankiw_shapiro_cross_country` comprueban que las dos rutas siguen
    dando el mismo objeto, para que la afirmación de este docstring sea
    exigible y no una aspiración. Devuelve ``(None, 0)`` si el archivo no está.
    """
    ruta = ruta_dato(_MS_VINTAGES)
    if not ruta.exists():
        return None, 0
    from puremacro.fetch.realtime import (VintagePanel, seasonal_signature,
                                          SEASONAL_MIN_OBS, SEASONAL_WINDOW)

    s = pd.read_csv(ruta, dtype={"edition": str})
    rev = VintagePanel(df=pd.DataFrame({
        "country": s["code"].astype(str), "variable": s["variable"].astype(str),
        "date": pd.PeriodIndex(s["date"].astype(str), freq="Q").to_timestamp(),
        "vintage": pd.to_datetime(s["edition"], format="%Y%m"),
        "value": pd.to_numeric(s["value"]), "provider": "oecd_stes",
        "series_id": s["code"].astype(str) + ".Q.B1GQ_Q...", "units": "level"}))

    # El cribado: quién llega sin desestacionalizar y con cuánta fuerza. Aquí
    # ya no sirve para tirar nada — solo para contarlo y para las guardias.
    firma = seasonal_signature(rev)
    n_marcadas = int(firma["unadjusted"].sum())
    n_areas = int(firma.loc[firma["unadjusted"], "country"].nunique())

    # El filtro, sobre TODAS las ediciones y no solo sobre las marcadas:
    # pasárselo a unas y no a otras es exactamente la mezcla de procedimientos
    # que se quiere evitar, y el contraste se estima área por área.
    lo, hi = pd.Timestamp(SEASONAL_WINDOW[0]), pd.Timestamp(SEASONAL_WINDOW[1])
    piezas = []
    for _, sub in rev.df.groupby(["country", "variable"], sort=True):
        piv = (sub.pivot_table(index="date", columns="vintage", values="value")
                  .sort_index())
        g = np.log(piv).diff()
        q = pd.Index(g.index.quarter)
        dentro = (g.index >= lo) & (g.index < hi)
        qd = q[dentro]
        m = g[dentro].groupby(qd).mean().reindex([1, 2, 3, 4])
        n_q = g[dentro].groupby(qd).count().reindex([1, 2, 3, 4]).fillna(0)
        # Las primerísimas ediciones, que terminan en 1998, no llegan a
        # SEASONAL_MIN_OBS dentro de la ventana: se estiman sobre su muestra
        # entera, que para ellas es anterior a la pandemia de todos modos.
        corta = (n_q.sum() < SEASONAL_MIN_OBS).to_numpy()
        if corta.any():
            entera = g.groupby(q).mean().reindex([1, 2, 3, 4])
            m.loc[:, corta] = entera.loc[:, corta]
        m = m.fillna(0.0)
        m = m - m.mean(axis=0)       # centrado: se quita el perfil, no la media
        factor = m.cumsum()          # periódico por construcción: factor[4] = 0
        clave = pd.MultiIndex.from_arrays([sub["date"].dt.quarter,
                                           sub["vintage"]])
        piezas.append(sub.assign(
            value=sub["value"].to_numpy()
            * np.exp(-factor.stack().reindex(clave).to_numpy())))
    rev_sa = VintagePanel(
        df=pd.concat(piezas, ignore_index=True),
        metadata={"seasonal": "quarterly dummies within edition"})

    # Guardias del tratamiento: el cribado tiene que encontrar lo que encuentra
    # el cuaderno, el filtro tiene que dejar el archivo entero en pie —esa es
    # toda la diferencia con tirar— y detrás no puede quedar estacionalidad.
    n_ed = len(rev.df[["country", "vintage"]].drop_duplicates())
    assert n_ed == _MS_EDICIONES, (n_ed, _MS_EDICIONES)
    assert n_marcadas == _MS_MARCADAS, (n_marcadas, _MS_MARCADAS)
    assert n_areas == _MS_AREAS_MARCADAS, (n_areas, _MS_AREAS_MARCADAS)
    assert len(rev_sa.df) == len(rev.df), (len(rev_sa.df), len(rev.df))
    assert float(seasonal_signature(rev_sa)["seasonal_range"].max()) < 1e-6
    return rev_sa, n_marcadas


# ranura: media_alta  usos: Slides01mav.tex (marco 8, «El pasado no está escrito: Mankiw--Shapiro en 42 economías»; columna 0.51)
def fig_mankiw_shapiro_cross_country(refresh: bool = False) -> None:
    """Test de Mankiw-Shapiro sobre las revisiones del PIB, 42 áreas.

    Reemplaza la versión de cinco países que traía tres coeficientes tecleados
    desde la literatura: aquí las 42 áreas del archivo de revisiones de la
    OCDE se estiman de verdad, con el mismo tratamiento estacional que T01_B
    §4.1 —un solo filtro de ficticias trimestrales sobre las 11.503 ediciones,
    en vez de tirar las 501 que llegan en bruto— y errores de Newey-West. Las
    guardias del final son las cifras que el mazo A1 escribe con letra.

    Dibujo: dos paneles apilados a ranura «media_alta» (la columna de la
    lámina es estrecha y alta): A, la regresión de EUA y México con la
    etiqueta sobre cada recta; B, las 42 áreas ordenadas, con los cinco
    países de la tabla de la lámina nombrados al final de su intervalo y la
    clave de marcadores escrita en la franja superior del panel. Sin leyenda
    ni nota de fuente.
    """
    panel, n_marcadas = _ms_panel_vintages()
    if panel is None:
        print(f"  [aviso] falta {_MS_VINTAGES}; se omite la figura")
        return
    import warnings
    from matplotlib import patheffects
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = panel.news_or_noise_panel(hac_lags="auto", min_obs=12)
        res = {c: panel.news_or_noise(c, hac_lags="auto")
               for c in ("USA", "MEX")}
    tab = tab[tab["ok"]].sort_values("beta_on_preliminary").reset_index(drop=True)

    # Guardias del resultado. Lo que sigue es, número por número, lo que el
    # mazo A1 afirma en la diapositiva «El pasado no está escrito» y lo que
    # T01_B §4.1 imprime: mientras coincidan, la diapositiva y el cuaderno no
    # pueden discrepar; en cuanto dejen de coincidir, esto salta antes de que
    # el mazo se imprima con una cifra que ya no es cierta. El recuento de
    # países excluye la zona euro, que no es un país. Las tolerancias son
    # media unidad de la última cifra que el mazo escribe: si el tercer
    # decimal se mueve, la guardia salta — con 0.002 no saltaba, y el
    # -0.099 del tratamiento viejo se colaba por debajo.
    #
    # De estas cifras salen las tres viñetas de la lámina: «beta<0 en 33 de
    # 41 países», «un positivo significativo: Portugal (p=0.045)», «solo 18
    # de los 41 países rechazan al 5%» (los 17 negativos mas Portugal) y «en
    # los otros 23 el intervalo cruza el cero», «mediana -0.072», «positiva
    # en 37 de 41 (+0.30 pp al ano)».
    paises = tab[~tab["country"].isin(_MS_AGREGADOS)]
    _neg = paises["beta_on_preliminary"] < 0
    _sig = paises["p_beta_on_preliminary"] < 0.05
    n_neg, n_signeg = int(_neg.sum()), int((_neg & _sig).sum())
    sigpos = sorted(paises.loc[~_neg & _sig, "country"])
    mediana_pais = float(paises["beta_on_preliminary"].median())
    n_sesgo_pos = int((paises["mean_revision"] > 0).sum())
    sesgo_anual = 4.0 * float(paises["mean_revision"].median())
    assert (len(paises), n_neg, n_signeg) == (41, 33, 17), \
        (len(paises), n_neg, n_signeg)
    # Portugal es el único beta significativamente POSITIVO, y es un hecho del
    # tratamiento nuevo: con el archivo tirando las ediciones marcadas el
    # recuento de positivos era cero, y ese cero era un artefacto.
    assert sigpos == ["PRT"], sigpos
    assert abs(mediana_pais - (-0.072)) < 0.0005, mediana_pais
    assert n_sesgo_pos == 37 and abs(sesgo_anual - 0.30) < 0.005, \
        (n_sesgo_pos, sesgo_anual)
    for _c, _b in _MS_TABLA_A1.items():
        _v = float(tab.loc[tab["country"] == _c, "beta_on_preliminary"].iloc[0])
        assert abs(_v - _b) < 0.0005, (_c, _v, _b)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=LAMINA["media_alta"], layout="constrained",
        gridspec_kw={"height_ratios": [0.8, 1.5]})
    halo = [patheffects.withStroke(linewidth=2.5, foreground=FONDO)]

    # --- A. la regresión, EUA y México --------------------------------
    # EUA en tinta (S1, puntos llenos), México en el gris de S2 (cuadrados):
    # la recta y su nube comparten el gris, y la etiqueta va sobre la recta
    # en el extremo izquierdo, donde las dos aún no se cruzan.
    gx = np.linspace(-3.5, 3.5, 100)
    for code, etiqueta, estilo, mk, alfa, dy, va in (
            ("USA", "EUA", S1, "o", 0.35, 3, "bottom"),
            ("MEX", "México", S2, "s", 0.55, -3, "top")):
        fr = panel.revisions(code)
        r = res[code]
        vis = fr[(fr["preliminary"].abs() < 10) & (fr["revision"].abs() < 6)]
        ax1.scatter(vis["preliminary"], vis["revision"], color=estilo["color"],
                    alpha=alfa, s=6, marker=mk, linewidths=0, zorder=2)
        recta = r.alpha_on_preliminary + r.beta_on_preliminary * gx
        ax1.plot(gx, recta, zorder=3, **{**estilo, "linewidth": 1.5})
        ax1.annotate(menos(f"{etiqueta}, $\\hat{{\\beta}}="
                           f"{r.beta_on_preliminary:+.3f}$"),
                     xy=(gx[0], recta[0]), xytext=(2, dy),
                     textcoords="offset points", ha="left", va=va,
                     color=TEXTO, zorder=4)
    ax1.axhline(0, color=SPINE, ls=":", lw=0.8)
    ax1.set_xlabel("Crecimiento preliminar (% trim.)")
    ax1.set_ylabel("Revisión (pp)")
    ax1.set_title("A. Revisión contra preliminar")
    ax1.set_xlim(-3.5, 3.5)
    ax1.set_ylim(-3.5, 3.5)
    ax1.set_yticks([-3, 0, 3])

    # --- B. las 42 áreas, ordenadas -----------------------------------
    n = len(tab)
    y = np.arange(n)
    beta = tab["beta_on_preliminary"].to_numpy()
    hi = beta + 1.96 * tab["se_beta_on_preliminary"].to_numpy()
    signif = ((tab["p_beta_on_preliminary"] < 0.05)
              & (tab["beta_on_preliminary"] < 0)).to_numpy()
    ax2.errorbar(beta, y, xerr=1.96 * tab["se_beta_on_preliminary"],
                 fmt="none", ecolor=tono(0.28), elinewidth=0.8, capsize=0,
                 zorder=1)
    ax2.scatter(beta[~signif], y[~signif], s=8, facecolors=FONDO,
                edgecolors=TEXTO, linewidths=0.7, zorder=2)
    ax2.scatter(beta[signif], y[signif], s=9, color=TINTA, linewidths=0,
                zorder=3)
    # Las dos verticales se cortan en la última fila: si corren todo el ylim
    # atraviesan la clave de la franja superior.
    y_tope = (n + 0.5 - (-1.5)) / ((n + 10.4) - (-1.5))
    ax2.axvline(0, color=SPINE, ls="--", lw=0.8, ymax=y_tope)
    # La mediana que la diapositiva cita es la de los países, sin el agregado
    # de la zona euro: dos cifras distintas con el mismo nombre en la misma
    # lámina es la manera más barata de que el mazo se contradiga solo.
    ax2.axvline(mediana_pais, color=NOTA, ls=":", lw=0.9, ymax=y_tope)
    # Franja superior: la clave de marcadores y el valor de la mediana, en
    # dos renglones por encima de la última área.
    y_clave = (n + 8.2, n + 1.6)
    for yy, lleno, texto in (
            (y_clave[0], True, f"$\\hat{{\\beta}}<0$ al 5% ({int(signif.sum())} de {n})"),
            (y_clave[1], False, "no significativo")):
        ax2.plot([-0.69], [yy], marker="o", ms=3.0, ls="none",
                 mfc=TINTA if lleno else FONDO, mec=TINTA if lleno else TEXTO,
                 mew=0.7, clip_on=False, zorder=5)
        ax2.annotate(texto, xy=(-0.69, yy), xytext=(6, 0),
                     textcoords="offset points", va="center", color=TEXTO)
    # La mediana se rotula al PIE de su propia vertical: a la altura de las
    # filas 1–3 quedaba tachada por dos IC largos, y arriba chocaba con la
    # clave. Abajo, las áreas con β̂ más negativo dejan libre el entorno de 0.
    ax2.annotate(menos(f"mediana {mediana_pais:+.3f}"),
                 xy=(mediana_pais, -1.1), xytext=(3, 0),
                 textcoords="offset points", ha="left", va="center",
                 color=NOTA)

    # Los cinco países de la tabla de la lámina, con su código al final de
    # su intervalo (dos de ellos van en filas contiguas: se separan un poco).
    for code, dy in (("MEX", 3.0), ("GBR", -3.0), ("DEU", -2.0),
                     ("ESP", 0.0), ("USA", 0.0)):
        fila = tab.index[tab["country"] == code]
        if not len(fila):
            continue
        i = int(fila[0])
        t = ax2.annotate(code, xy=(float(hi[i]), i), xytext=(3, dy),
                         textcoords="offset points", va="center",
                         color=TEXTO, fontweight="bold", zorder=6)
        t.set_path_effects(halo)
    ax2.set_yticks([])
    ax2.set_ylim(-1.5, n + 10.4)
    ax2.set_xlim(-0.72, 0.36)
    ax2.set_xticks([-0.6, -0.3, 0.0, 0.3])
    ax2.set_xlabel("$\\hat{\\beta}$ Mankiw–Shapiro (IC 95%)")
    ax2.set_title(f"B. Las {n} áreas, ordenadas")
    ax2.grid(axis="y", visible=False)
    guardar(fig, "fig_mankiw_shapiro_cross_country.pdf")



# ranura: dos_tercios  usos: Slides01mav.tex (marco 12, «Las cuentas son una cadena de añadas: medio siglo de composición»)
def fig_qna_largo_composicion(refresh: bool = False) -> None:
    """1. Medio siglo de composición del gasto: Japón y España.

    Las cuentas trimestrales vigentes empiezan en 1995. Las de España llegan a
    1970 y las de Japón a 1955 si se empalman las añadas archivadas, y la cuota
    sobre el PIB es el estadístico que ese empalme puede transportar: cociente
    de dos cifras a precios corrientes, misma moneda, mismo trimestre, inmune a
    la base de precios y al tipo de cambio. Las líneas verticales son las
    costuras, para que se vea que la serie es una cadena y no una medición.

    Dibujo: dos paneles a ranura «dos_tercios» con las dos cuotas etiquetadas
    junto a la línea; la franja clara marca las cuentas vigentes (1995+) y las
    líneas de puntos, las costuras, ambas anotadas en NOTA. Sin nota de fuente.
    """
    largo = (pd.read_csv(DATA / "oecd_qna_largo.csv", parse_dates=["date"])
               .set_index(["code", "date"]).sort_index())
    costuras = pd.read_csv(DATA / "oecd_qna_largo_seams.csv",
                           parse_dates=["date"])

    def quinquenios(code, clave):
        """La cuota en medias de cinco años, que es como se lee sin ruido."""
        s = largo.loc[code]
        cuota = 100.0 * s[clave] / s["gdp"]
        return cuota, cuota.groupby((cuota.index.year // 5) * 5).mean()

    fig, ejes = plt.subplots(1, 2, figsize=LAMINA["dos_tercios"], sharey=True,
                             layout="constrained")
    CLAVES = (("capform", S1), ("cons_gov", S2))
    T = pd.Timestamp
    cuotas = {}

    for ax, code, titulo in zip(ejes, ("JPN", "ESP"), ("Japón", "España")):
        s = largo.loc[code]
        for clave, estilo in CLAVES:
            cuota, _ = quinquenios(code, clave)
            cuotas[code, clave] = cuota
            ax.plot(cuota.index, cuota.to_numpy(),
                    **{**estilo, "linewidth": 1.3})
        ax.axvspan(T("1995-01-01"), s.index.max(),
                   facecolor=tono(0.05), edgecolor="none", zorder=0)
        for fecha in sorted(costuras.loc[costuras["code"] == code,
                                         "date"].unique()):
            ax.axvline(T(fecha), color=SPINE, lw=0.7, ls=":", zorder=1)
        ax.set_title(f"{titulo}, desde {s.index.min().year}")
        ax.set_ylim(2, 50)
        ax.set_xlim(T(f"{s.index.min().year - 1}-01-01"),
                    s.index.max() + pd.Timedelta(days=200))
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(20))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))

    ejes[0].set_ylabel("% del PIB")

    # Los nombres de las dos cuotas, en dos renglones porque los paneles son
    # estrechos: junto a la línea donde hay sitio, con flecha corta donde no.
    def nombrar(ax, texto, serie, fecha, xytext, ha, va, flecha=True):
        ax.annotate(texto, xy=(T(fecha), float(serie.asof(T(fecha)))),
                    xytext=xytext, ha=ha, va=va, color=TEXTO,
                    arrowprops={**FLECHA, "shrinkB": 2} if flecha else None)

    # Japon: el auge inversor, en medias quinquenales para no anotar ruido.
    _, k5 = quinquenios("JPN", "capform")
    pico = int(k5.idxmax())
    ejes[0].annotate(f"{k5.max():.0f}% en {pico}-{pico % 100 + 4}",
                     xy=(T(f"{pico + 2}-01-01"), k5.max()),
                     xytext=(T("1992-01-01"), 46.5),
                     color=NOTA, ha="center", va="center",
                     arrowprops=FLECHA)
    nombrar(ejes[0], "Inversión\nbruta", cuotas["JPN", "capform"],
            "2018-01-01", (T("2025-06-01"), 34.5), "right", "bottom")
    # Centrada en la banda libre entre las dos cuotas: con ha="right" en
    # 1992 el texto se salía por la izquierda del eje.
    ejes[0].annotate(f"{k5.loc[2010]:.0f}% en 2010-14",
                     xy=(T("2012-07-01"), k5.loc[2010]),
                     xytext=(T("1987-01-01"), 22.0), ha="center", va="center",
                     color=NOTA, arrowprops={**FLECHA, "shrinkB": 2})
    nombrar(ejes[0], "Consumo\npúblico", cuotas["JPN", "cons_gov"],
            "1966-01-01", (T("1957-01-01"), 15.5), "left", "bottom",
            flecha=False)
    ejes[0].annotate("franja: vigentes\npuntos: costuras",
                     xy=(0.03, 0.03), xycoords="axes fraction", color=NOTA,
                     ha="left", va="bottom")

    # Espana: el Estado del bienestar, mismo criterio.
    _, g5 = quinquenios("ESP", "cons_gov")
    nombrar(ejes[1], "Inversión\nbruta", cuotas["ESP", "capform"],
            "1986-01-01", (T("1969-06-01"), 36), "left", "bottom")
    nombrar(ejes[1], "Consumo\npúblico", cuotas["ESP", "cons_gov"],
            "2015-01-01", (T("2025-06-01"), 16.3), "right", "top",
            flecha=False)
    ejes[1].annotate(f"{g5.iloc[0]:.1f}%".replace(".", ","),
                     xy=(T("1972-07-01"), g5.iloc[0]),
                     xytext=(6, -4), textcoords="offset points",
                     color=NOTA, ha="left", va="top")
    ejes[1].annotate(f"{g5.loc[2020]:.1f}%".replace(".", ","),
                     xy=(T("2022-01-01"), g5.loc[2020]),
                     xytext=(-4, 30), textcoords="offset points",
                     color=NOTA, ha="center", arrowprops=FLECHA)
    ejes[1].annotate("se duplica 1975–93",
                     xy=(0.97, 0.03), xycoords="axes fraction", color=NOTA,
                     ha="right", va="bottom")
    guardar(fig, "fig_qna_largo_composicion.pdf")



# ranura: media  usos: Slides01mav.tex (marco 14), Slides02mav.tex (marco 5), Slides04mav.tex (marco 33), Slides05mav.tex (marco 20), Slides07mav.tex (marco 30) — todos media
def fig_peric_piric(refresh: bool = False) -> None:
    """2. PERIC y PIRIC en escala log, 1947–hoy.

    Dibujo a ranura «media»: las dos series con su nombre junto a la línea
    y la caída acumulada anotada en NOTA. Sin título ni nota de fuente.
    """
    peric = fred_series("PERIC", refresh=refresh)
    piric = fred_series("PIRIC", refresh=refresh)

    caida_peric = np.log(peric.iloc[0] / peric.iloc[-1])
    caida_piric = np.log(piric.iloc[0] / piric.iloc[-1])

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    ax.plot(peric.index, peric.values, **{**S1, "linewidth": 1.5})
    ax.plot(piric.index, piric.values, **{**S2, "linewidth": 1.5})
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(which="minor", visible=False)

    # Nombres junto a la línea, en 1985: el equipo por encima de su trazo
    # (que baja hacia la derecha) y la inversión total por debajo del suyo.
    t85 = pd.Timestamp("1985-01-01")
    ax.annotate("Equipo", xy=(t85, float(peric.asof(t85))), xytext=(2, 3),
                textcoords="offset points", ha="left", va="bottom",
                color=TEXTO)
    t78 = pd.Timestamp("1978-01-01")
    ax.annotate("Inversión total", xy=(t78, float(piric.asof(t78))),
                xytext=(-2, -3), textcoords="offset points", ha="right",
                va="top", color=TEXTO)
    ax.annotate(
        f"Caída desde 1947:\nequipo ÷{np.exp(caida_peric):.0f}\n"
        f"inversión total ÷{np.exp(caida_piric):.1f}".replace(".", ","),
        xy=(0.03, 0.04), xycoords="axes fraction", color=NOTA, va="bottom")

    ax.set_ylabel("Precio relativo (índice, log)")
    ax.set_xlim(pd.Timestamp("1946-01-01"), pd.Timestamp("2027-01-01"))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(20))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    guardar(fig, "fig_peric_piric.pdf")



# ranura: dos_tercios  usos: Slides01mav.tex (marco 25, «HP y Hamilton no cuentan la misma historia en 2019»)
def fig_hp_vs_hamilton(refresh: bool = False) -> None:
    """3. Ciclo HP vs Hamilton + sesgo de punto final del HP.

    Dibujo panorámico en dos columnas a ranura «ancha» (5.5 x 2.5 in) para
    máxima visibilidad en proyección: A, la muestra completa 1947–hoy; B, el
    acercamiento 2014–2019Q4 con el sesgo de punto final del filtro bilateral.
    """
    gdp = fred_series("GDPC1", refresh=refresh)
    y = 100.0 * np.log(gdp)

    cyc_hp, _ = hp_filter(y, 1600.0)
    cyc_ham_arr, _ = hamilton_filter(y, 8, 4)
    cyc_ham = pd.Series(cyc_ham_arr, index=y.index)

    y_pre = y.loc[:"2019-12-31"]
    cyc_hp_pre, _ = hp_filter(y_pre, 1600.0)
    cyc_ham_pre_arr, _ = hamilton_filter(y_pre, 8, 4)
    cyc_ham_pre = pd.Series(cyc_ham_pre_arr, index=y_pre.index)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"],
                                   layout="constrained")
    T = pd.Timestamp
    halo = _halo(FONDO)

    ax1.axhline(0.0, color=SPINE, lw=0.8, ls="-")
    ax1.plot(cyc_hp.index, cyc_hp.values, **{**S1, "linewidth": 1.15}, zorder=3)
    ax1.plot(cyc_ham.index, cyc_ham.values, **{**S2, "linewidth": 1.15}, zorder=2)

    p_hp = T("2000-01-01")
    ax1.annotate("HP (λ = 1600)", xy=(p_hp, float(cyc_hp.loc[p_hp])),
                 xytext=(T("1986-01-01"), 9.6), ha="center", va="center",
                 color=TINTA, arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    p_ham = cyc_ham.loc["2008-01-01":"2010-12-31"].idxmin()
    ax1.annotate("Hamilton (h = 8, p = 4)", xy=(p_ham, float(cyc_ham.loc[p_ham])),
                 xytext=(T("1984-01-01"), -10.8), ha="center", va="center",
                 color=TEXTO, arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.set_xlim(cyc_hp.index[0], cyc_hp.index[-1] + pd.Timedelta(days=180))
    ax1.set_ylim(-13.2, 12.6)
    ax1.set_yticks([-10, -5, 0, 5, 10])
    ax1.xaxis.set_major_locator(matplotlib.dates.YearLocator(20))
    ax1.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax1.set_ylabel("% respecto a tendencia")
    ax1.set_title("A. Ciclo en EUA, 1947–hoy")

    ini, fin = T("2014-01-01"), T("2019-10-01")
    w = slice(ini, fin)
    ax2.axhline(0.0, color=SPINE, lw=0.8, ls="-")
    ax2.plot(cyc_hp.loc[w].index, cyc_hp.loc[w].values,
             label="HP, completa", **{**S1, "linewidth": 1.55}, zorder=4)
    ax2.plot(cyc_hp_pre.loc[w].index, cyc_hp_pre.loc[w].values,
             label="HP, hasta 2019", **{**S4, "linewidth": 1.7}, zorder=4)
    ax2.plot(cyc_ham.loc[w].index, cyc_ham.loc[w].values,
             label="Hamilton", **{**S2, "linewidth": 1.45}, zorder=3)
    ax2.plot(cyc_ham_pre.loc[w].index, cyc_ham_pre.loc[w].values,
             label="_hamilton_pre", **{**S3, "linewidth": 1.35}, zorder=2)

    gap_hp = float(cyc_hp_pre.loc[fin] - cyc_hp.loc[fin])
    gap_ham = float((cyc_ham_pre.loc[w] - cyc_ham.loc[w]).abs().max())
    ax2.plot([fin, fin], [float(cyc_hp.loc[fin]), float(cyc_hp_pre.loc[fin])],
             color=TINTA, lw=1.0, ls=":", zorder=5)
    ax2.annotate(
        menos(f"revisión HP: {gap_hp:+.1f} pp"),
        xy=(fin, float((cyc_hp.loc[fin] + cyc_hp_pre.loc[fin]) / 2)),
        xytext=(T("2016-07-01"), 2.35), ha="center", va="center",
        color=TINTA, arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    gap_ham_txt = f"{gap_ham:.2f}".replace(".", ",")
    ax2.annotate(
        f"Hamilton máx. cambio: {gap_ham_txt} pp",
        xy=(0.03, 0.05), xycoords="axes fraction", color=NOTA, va="bottom",
        fontsize=6.4).set_path_effects(halo)
    ax2.set_title("B. Punto final, 2014–2019")
    ax2.set_xlim(ini, T("2022-02-01"))
    ax2.set_ylim(-2.1, 2.85)
    ax2.set_yticks([-2, -1, 0, 1, 2])
    ax2.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
    ax2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    etiquetar(ax2, donde="fin", fuera=True, dx=4)
    guardar(fig, "fig_hp_vs_hamilton.pdf")



# ranura: dos_tercios  usos: Slides01mav.tex (marco 48, «La PTF de EUA se desacelera desde ~2004…»); también Slides03mav.tex (marco 8) y Slides07mav.tex (marco 21) a media
def fig_fernald(refresh: bool = False) -> None:
    """4. PTF de Fernald: dtfp vs dtfp_util, media móvil de 20 trimestres.

    Dibujo a ranura «dos_tercios»: dos series nombradas con flecha desde
    las zonas libres (se cruzan todo el tiempo), el quiebre de 2005 como
    línea vertical y las medias del episodio en NOTA. Sin título ni nota de
    fuente.
    """
    df = fernald_tfp(refresh=refresh).set_index("date")
    mm = df[["dtfp", "dtfp_util"]].rolling(20, min_periods=20).mean()

    # Medias del episodio clásico: auge 1995–2004 vs desaceleración 2005–2019.
    m_auge = df.loc["1995-01-01":"2004-12-31", "dtfp_util"].mean()
    m_post = df.loc["2005-01-01":"2019-12-31", "dtfp_util"].mean()

    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    ax.axhline(0.0, color=SPINE, lw=0.8, ls="-")
    ax.axvline(pd.Timestamp("2005-01-01"), color=SPINE, lw=0.9, ls="-")
    # Protagonista (ajustada por utilización) = S1; la cruda acompaña en S2.
    ax.plot(mm.index, mm["dtfp_util"], **{**S1, "linewidth": 1.6})
    ax.plot(mm.index, mm["dtfp"], **{**S2, "linewidth": 1.4})

    T = pd.Timestamp
    p1 = T("1976-01-01")
    ax.annotate("PTF ajustada\npor utilización",
                xy=(p1, float(mm["dtfp_util"].asof(p1))),
                xytext=(T("1984-01-01"), 2.9), ha="center", va="center",
                color=TEXTO, arrowprops={**FLECHA, "shrinkB": 2})
    p2 = T("2016-01-01")
    ax.annotate("PTF cruda", xy=(p2, float(mm["dtfp"].asof(p2))),
                xytext=(T("2017-01-01"), -0.85), ha="center", va="center",
                color=TEXTO, arrowprops={**FLECHA, "shrinkB": 2})
    ax.annotate(
        f"PTF ajustada: {m_auge:.1f}% en 1995–2004,\n"
        f"{m_post:.1f}% en 2005–2019".replace(".", ","),
        xy=(0.98, 0.97), xycoords="axes fraction", color=NOTA, ha="right",
        va="top")

    ax.set_ylabel("%, media móvil de 20 trim.")
    ax.set_xlim(T("1950-01-01"), T("2027-01-01"))
    ax.set_ylim(-1.2, 4.3)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(10))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    guardar(fig, "fig_fernald_ptf.pdf")



# ranura: media  usos: Slides05mav.tex (marcos 2 y 17), Slides04mav.tex (marco 22), Slides07mav.tex (marco 3) a media; Slides02mav.tex (marco 39) a dos_tercios
def fig_gali(refresh: bool = False) -> None:
    """5. Galí (1999): IRF de las horas ante un choque tecnológico (BQ).

    Dibujo a ranura «media»: un panel, banda bootstrap en BANDA, el impacto
    anotado en NOTA. Sin título ni nota de fuente.
    """
    data = datos_gali(refresh=refresh).loc[:"2007-12-31"]
    Y = data[["dprod", "dh"]].to_numpy()
    res = bq_svar(Y, p=4, horizon=12, permanent_var_idx=0, n_boot=500, seed=0)

    # Normalización de signo: el choque tecnológico sube la productividad
    # en el largo plazo. Con horas en diferencias, la IRF acumulada de dh
    # ES la respuesta del nivel de horas.
    sgn = 1.0 if res.irf_point[-1, 0, 0] >= 0 else -1.0
    irf = sgn * res.irf_point[:, 1, 0]
    lo = sgn * (res.irf_lower if sgn > 0 else res.irf_upper)[:, 1, 0]
    hi = sgn * (res.irf_upper if sgn > 0 else res.irf_lower)[:, 1, 0]
    if irf[0] >= 0:
        raise RuntimeError(
            f"la respuesta de las horas en impacto debe ser NEGATIVA; "
            f"salió {irf[0]:+.3f} — revisar normalización de signo")

    hs = np.arange(len(irf))
    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    ax.fill_between(hs, lo, hi, color=BANDA, linewidth=0, zorder=1)
    ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
    ax.plot(hs, irf, marker="o", ms=3.0, zorder=3, **{**S1, "linewidth": 1.6})

    ax.annotate(menos(f"impacto: {irf[0]:+.2f}%"),
                xy=(0, irf[0]), xytext=(14, -18), textcoords="offset points",
                color=NOTA, arrowprops=FLECHA)
    ax.annotate("banda bootstrap 90%", xy=(0.97, 0.05),
                xycoords="axes fraction", ha="right", va="bottom", color=NOTA)

    ax.set_xlabel("Trimestres tras el choque")
    ax.set_ylabel("Horas per cápita (%)")
    ax.set_xticks(hs[::2])
    guardar(fig, "fig_gali_bq_horas.pdf")



# ranura: media  usos: Slides01mav.tex (marco 30, «Vacantes y desempleo se mueven en contra: la curva de Beveridge»); Slides08mav.tex (marco 33) media; Slides05mav.tex (marco 48) y Slides07mav.tex (marco 12) más pequeñas
def fig_beveridge(refresh: bool = False) -> None:
    """6. Curva de Beveridge de EUA, dic-2000–hoy.

    Cuatro episodios que narra el frame de B2 — expansión 2001–07,
    recuperación larga 2009–19, COVID y desplazamiento 2020–23,
    normalización 2023→ — cada uno con su marcador (EPISODIO_MARCA) y su
    gris, y el nombre del episodio escrito junto a su nube en vez de
    leyenda. Las transiciones entre episodios (la Gran Recesión
    2008–mediados de 2009) quedan en la trayectoria tenue de fondo para que
    la curva no se rompa. Dibujo a ranura «media»; sin título ni fuente.
    """
    jtsjol = fred_series("JTSJOL", refresh=refresh)
    clf = fred_series("CLF16OV", refresh=refresh)
    unrate = fred_series("UNRATE", refresh=refresh)

    df = pd.concat({"v": 100.0 * jtsjol / clf, "u": unrate}, axis=1).dropna()
    df = df.loc["2000-12-01":]

    # Scatter por episodios B&N: marcador distinto + gris escalonado con
    # borde en tinta — la fotocopia distingue episodios por la FORMA.
    tramos = [
        ("2001–07", df.loc[:"2007-12-31"]),
        ("2009–19", df.loc["2009-07-01":"2019-12-31"]),
        ("2020–23", df.loc["2020-01-01":"2023-06-30"]),
        ("2023→", df.loc["2023-07-01":]),
    ]
    tam = {"o": 2.9, "s": 2.6, "^": 3.3, "D": 2.4}  # área visual pareja
    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    # Trayectoria completa en gris tenue: conecta los episodios (la Gran
    # Recesión 2008-2009 no es un "episodio" del frame, pero sí ocurrió).
    ax.plot(df["u"], df["v"], color=tono(0.22), lw=0.7, ls="-", zorder=1)
    for (etiqueta, tramo), marca, g in zip(tramos, EPISODIO_MARCA,
                                           EPISODIO_GRIS):
        ax.plot(tramo["u"], tramo["v"], ls="none", marker=marca,
                ms=tam[marca], mfc=g, mec=TINTA, mew=0.4, zorder=3)

    # El nombre de cada episodio, junto a su nube (el de 2023→ con una
    # flecha corta, porque su nube se solapa con el final de 2009–19).
    for texto, xy in (("2001–07", (5.1, 1.75)), ("2009–19", (8.9, 3.15)),
                      ("2020–23", (9.6, 5.4))):
        ax.annotate(texto, xy=xy, ha="center", va="center", color=TEXTO,
                    fontweight="bold")
    p_23 = df.loc["2023-10-01"]
    ax.annotate("2023→", xy=(p_23["u"], p_23["v"]), xytext=(4.75, 5.6),
                ha="left", va="center", color=TEXTO, fontweight="bold",
                arrowprops={**FLECHA, "shrinkB": 3})

    # Flechas de dirección: la recuperación 2009–2019 recorre la curva
    # hacia el noroeste; en mar.–abr. 2020 salta hacia el este (la flecha se
    # arquea por encima para no pisar los episodios de abajo).
    p0, p1 = df.loc["2011-01-01"], df.loc["2014-01-01"]
    ax.annotate("", xy=(p1["u"], p1["v"]), xytext=(p0["u"], p0["v"]),
                arrowprops={**FLECHA, "shrinkA": 2, "shrinkB": 2}, zorder=4)
    p0, p1 = df.loc["2020-03-01"], df.loc["2020-04-01"]
    ax.annotate("", xy=(p1["u"], p1["v"]), xytext=(p0["u"], p0["v"]),
                arrowprops={**FLECHA, "shrinkA": 3, "shrinkB": 4,
                            "connectionstyle": "arc3,rad=-0.22"}, zorder=4)

    # Hitos: el salto de abril de 2020, el máximo de 2022 y el último dato.
    p_abr20 = df.loc["2020-04-01"]
    ax.annotate("abr. 2020", xy=(p_abr20["u"], p_abr20["v"]),
                xytext=(-6, -14), textcoords="offset points", ha="right",
                color=NOTA, arrowprops=FLECHA)
    i_max = df.loc["2022-01-01":, "v"].idxmax()
    p_max = df.loc[i_max]
    ax.annotate(f"{i_max.year}", xy=(p_max["u"], p_max["v"]),
                xytext=(12, 2), textcoords="offset points", va="center",
                color=NOTA, arrowprops=FLECHA)
    p_fin = df.iloc[-1]
    ax.annotate("hoy", xy=(p_fin["u"], p_fin["v"]), xytext=(9, 8),
                textcoords="offset points", color=NOTA, arrowprops=FLECHA)
    p_09 = df.loc["2009-07-01"]
    # Arriba del punto: con (5, −9) los dígitos caían sobre la espina del eje x.
    ax.annotate("2009", xy=(p_09["u"], p_09["v"]), xytext=(6, 3),
                textcoords="offset points", color=NOTA)


    ax.set_xlabel("Tasa de desempleo (%)")
    ax.set_ylabel("Vacantes (% fuerza laboral)")
    ax.set_xticks([4, 6, 8, 10, 12, 14])
    guardar(fig, "fig_beveridge_eua.pdf")



# ranura: ancha  usos: Slides01mav.tex (marco 29, «Corea y México cuentan transición y volatilidad, no senda balanceada»)
def fig_kaldor(refresh: bool = False) -> None:
    """7. (Opcional) C/Y e I/Y reales para MEX/USA/KOR desde 1995.

    Dibujo: dos paneles a ranura «ancha», cada país etiquetado al final de
    su línea. Sin título ni nota de fuente (la salvedad de la base fija de
    México va en la lámina).
    """
    df = qna_kaldor(refresh=refresh)
    piv = df.pivot_table(index=["code", "date"], columns="variable",
                         values="value").reset_index()
    piv["share_c"] = 100.0 * np.exp(piv["log_con_real"] - piv["log_gdp_real"])
    piv["share_i"] = 100.0 * np.exp(piv["log_gfcf_real"] - piv["log_gdp_real"])

    estilos = {"USA": S1, "MEX": S2, "KOR": S3}  # escalera fija B&N
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharex=True,
                                   layout="constrained")
    for ax, col, titulo in ((ax1, "share_c", "Consumo / PIB"),
                            (ax2, "share_i", "Inversión (FBCF) / PIB")):
        for code in ("USA", "MEX", "KOR"):
            sub = piv[piv["code"] == code].sort_values("date")
            ax.plot(sub["date"], sub[col], label=code,
                    **{**estilos[code], "linewidth": 1.5})
        ax.set_title(titulo)
        ax.set_xlim(pd.Timestamp("1995-01-01"), pd.Timestamp("2030-01-01"))
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(10))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        etiquetar(ax, donde="fin", fuera=True)
    ax1.set_ylabel("% del PIB (volúmenes)")
    guardar(fig, "fig_kaldor_ratios.pdf")



# ranura: ancha  usos: Slides01mav.tex (marco 45, hoy a .55\linewidth: ver nota) y Slides08mav.tex (marco 7, hoy a .75\linewidth)
def fig_labor_share(refresh: bool = False) -> None:
    """8. (Opcional) Labor share crudo comp_total/va, EU-KLEMS 2023.

    B&N: seis series superpuestas no caben en la escalera; small multiples
    2×3 — cada país en tinta con los otros cinco de contexto en gris claro.
    Una rejilla 2×3 no se lee a media columna, así que se dibuja a ranura
    «ancha» (5.5 × 2.5): los dos mazos que la incluyen tienen que pasar a
    width=\\linewidth.

    Lo que los paneles dibujan, ni más ni menos. Leído el CSV que alimenta la
    figura (data_curso/klems_labor_share.csv, serie CRUDA sin ajuste por
    autoempleo), de 1995 a 2020 el labor share sube en cinco de los seis
    países y solo baja en Japón (55.8→53.8); en EUA esa «subida» 1995→2020
    es un artefacto de la ruptura de 1996/97 (comp_total +20% en un año), y
    lo que hay de verdad es una caída sostenida desde el máximo de 2000:
    61.1%→56.7%. En los demás no la hay: DEU 59.2→61.1, FRA 56.7→58.1, ITA
    40.9→45.3, ESP 53.7→54.5 (2000→2020). Por eso el título de la lámina NO
    puede decir «la caída del labor share es global»: los datos de esta
    figura no lo sostienen. Lo que sí muestran: (i) niveles muy distintos
    entre países —de 45.3% en Italia a 61.1% en Alemania en 2020, casi 16
    puntos— y (ii) trayectorias que no van todas en la misma dirección. La
    figura ya no lleva título ni nota: ese texto vive en la lámina (la
    ruptura de EUA en 1996/97 y el 2020 de DEU/ITA/ESP incluidos).

    BITÁCORA (cerrado): el frame de Slides01mav que incluye esta figura se
    titulaba «La caída del labor share es global» y afirmaba pendiente
    negativa en los seis paneles. Ya no: hoy se titula «Con estos seis países
    la caída no se ve — y eso ya es una lección de medición» y su viñeta de
    lectura está alineada con el CSV. Queda como nota de contexto que el
    hecho estilizado de la literatura (Karabarbounis–Neiman) se mide sobre el
    labor share AJUSTADO por ingreso mixto/autoempleo (Gollin), no sobre
    comp_total/va crudo: el choque es deliberado y es el momento docente.
    """
    df = klems_labor_share(refresh=refresh).copy()
    df["ls"] = 100.0 * df["labor_share"]
    orden = ["USA", "DEU", "FRA", "ITA", "ESP", "JPN"]

    fig, axes = plt.subplots(2, 3, figsize=LAMINA["ancha"], sharex=True,
                             sharey=True, layout="constrained")
    for ax, code in zip(axes.flat, orden):
        for otro in orden:  # contexto: los demás países en gris claro
            if otro == code:
                continue
            sub = df[df["code"] == otro].sort_values("year")
            ax.plot(sub["year"], sub["ls"], color=tono(0.22), lw=0.7, ls="-")
        sub = df[df["code"] == code].sort_values("year")
        ax.plot(sub["year"], sub["ls"], **{**S1, "linewidth": 1.5})
        ax.set_title(code)
        ax.annotate(f"{sub['ls'].iloc[-1]:.0f}",
                    xy=(sub["year"].iloc[-1], sub["ls"].iloc[-1]),
                    xytext=(3, 0), textcoords="offset points", va="center",
                    color=TINTA)
        ax.set_xlim(1995, 2025)
        ax.set_xticks([2000, 2010, 2020])
    for ax in axes[:, 0]:
        ax.set_ylabel("Comp. / VA (%)")
    guardar(fig, "fig_labor_share_klems.pdf")



# ===========================================================================
# Tanda 2 — datos (figuras pendientes de los mazos A2–B2)
# ===========================================================================
def tramos_recesion_nber(*, refresh: bool = False) -> list[tuple]:
    """Tramos (inicio, fin) de recesión NBER a partir de USREC (FRED)."""
    usrec = fred_series("USREC", refresh=refresh)
    spans, inicio = [], None
    for fecha, v in usrec.items():
        if v >= 0.5 and inicio is None:
            inicio = fecha
        elif v < 0.5 and inicio is not None:
            spans.append((inicio, fecha))
            inicio = None
    if inicio is not None:
        spans.append((inicio, usrec.index[-1]))
    return spans


def sombrear_recesiones(ax: plt.Axes, *, desde=None, hasta=None,
                        refresh: bool = False) -> None:
    """Bandas NBER universales en #808080 con alpha=0.20 y borde #767676."""
    for ini, fin in tramos_recesion_nber(refresh=refresh):
        if desde is not None and fin < desde:
            continue
        if hasta is not None and ini > hasta:
            continue
        a = ini if desde is None else max(ini, desde)
        b = fin if hasta is None else min(fin, hasta)
        ax.axvspan(a, b, facecolor=RECESION_HEX, alpha=RECESION_ALPHA,
                   edgecolor=SPINE, lw=0.6, linestyle=":", zorder=0)


def urate_mex_usa(*, refresh: bool = False) -> pd.DataFrame:
    """Tasa de desempleo trimestral SA (%) para MEX y USA.

    Fuente primaria: ILOSTAT LFS vía puremacro (X13 del lado cliente).
    Plan B: FRED (LRUN64TTMXQ156S para MEX, UNRATE trimestral para USA).
    Cachea en data_curso/ilostat_urate_mex_usa.csv con columna ``fuente``.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "ilostat_urate_mex_usa.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    try:
        from puremacro.fetch.labor_ilostat import fetch_ilostat_lfs_panel
        panel = fetch_ilostat_lfs_panel(
            countries=["MEX", "USA"], sexes=("_T",), ages=("Y_GE15",),
            frequency="Q", adjustment="SA", refresh=refresh)
        ilo = panel[["code", "date", "urate"]].dropna().copy()
        ilo["urate"] = 100.0 * ilo["urate"]  # ILOSTAT la reporta como fracción
        ilo["fuente"] = "ILOSTAT"
    except Exception as exc:  # noqa: BLE001 — plan B documentado
        print(f"  [aviso] ILOSTAT falló ({exc}); uso FRED para ambos países")
        ilo = pd.DataFrame(columns=["code", "date", "urate", "fuente"])

    # Plan B país por país: MEX no publica urate en el dataflow LFS de
    # ILOSTAT (hay desempleados pero no fuerza laboral) — se rellena con
    # FRED lo que falte en la ventana 2005–2025.
    partes = [ilo]
    fred_ids = {"MEX": "LRUN64TTMXQ156S",  # ya trimestral y SA
                "USA": "UNRATE"}
    for code, sid in fred_ids.items():
        sub = ilo[(ilo["code"] == code) & (ilo["date"] >= "2005-01-01")]
        if len(sub) >= 20:
            continue
        print(f"  [aviso] ILOSTAT sin urate utilizable para {code}; "
              f"uso FRED ({sid})")
        s = fred_series(sid, refresh=refresh)
        if sid == "UNRATE":
            s = s.resample("QS").mean()
        partes = [p[p["code"] != code] for p in partes]
        partes.append(pd.DataFrame({"code": code, "date": s.index,
                                    "urate": s.values, "fuente": "FRED"}))
    df = pd.concat(partes, ignore_index=True)
    faltan = {"MEX", "USA"} - set(df["code"])
    if faltan:
        raise RuntimeError(f"sin datos de desempleo para {sorted(faltan)}")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name} (fuente: {df['fuente'].iloc[0]})")
    return df


def qna_scb(*, refresh: bool = False) -> pd.DataFrame:
    """Panel largo de log-niveles reales (C, I, Y) para MEX/USA/KOR/DEU.

    Reutiliza qna_kaldor() (USA/KOR base L; MEX base Q) y añade DEU vía
    fetch_qna_expenditure. Cachea en data_curso/oecd_qna_scb.csv.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "oecd_qna_scb.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    base = qna_kaldor(refresh=refresh)
    from puremacro.fetch.oecd_qna_expenditure import fetch_qna_expenditure
    deu = fetch_qna_expenditure(["DEU"], start_period="1995")
    if deu.empty:
        raise RuntimeError("fetch_qna_expenditure devolvió vacío para DEU")
    deu = deu[deu["variable"].isin(
        ["log_gdp_real", "log_con_real", "log_gfcf_real"])].copy()
    deu["price_base"] = "L"
    df = pd.concat(
        [base, deu[["code", "date", "variable", "value", "price_base"]]],
        ignore_index=True).dropna(subset=["value"])
    df = df.sort_values(["code", "variable", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return df


def serie_epu_usa(*, refresh: bool = False) -> pd.Series:
    """EPU mensual de EUA (Baker–Bloom–Davis) vía puremacro; cache CSV."""
    DATA.mkdir(exist_ok=True)
    cache = DATA / "epu_usa_mensual.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        return pd.Series(df["epu"].to_numpy(),
                         index=pd.to_datetime(df["date"]), name="epu")
    from puremacro.fetch import epu as epu_mod
    largo = epu_mod.fetch(refresh=refresh)
    usa = largo[largo["code"] == "USA"].sort_values("date")
    s = pd.Series(usa["value"].to_numpy(), index=pd.to_datetime(usa["date"]),
                  name="epu")
    pd.DataFrame({"date": s.index, "epu": s.values}).to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return s


def serie_jln_usa(*, refresh: bool = False) -> pd.DataFrame:
    """Incertidumbre macro JLN (h=1,3,12) mensual vía puremacro; cache CSV."""
    DATA.mkdir(exist_ok=True)
    cache = DATA / "jln_macro_usa.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")
    from puremacro.fetch import jln as jln_mod
    largo = jln_mod.fetch(refresh=refresh)
    ancho = largo.pivot_table(index="date", columns="variable", values="value")
    ancho = ancho.rename(columns={f"jln_macro_{h}": f"h{h}" for h in (1, 3, 12)})
    ancho.reset_index().to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return ancho


def pgd_fernald(*, refresh: bool = False) -> dict:
    """PGD didáctico sobre la PTF de Fernald: tendencia cuadrática + AR(1).

    a_t = Σ dtfp/4 (nivel en 100·log, 1947=0); tendencia cuadrática por MCO;
    AR(1) sobre el residuo u_t; devuelve dict con a, tendencia, u, eps, rho.

    OJO: se usa dtfp, la PTF CRUDA, no dtfp_util. No es indiferente para el
    diagnóstico de volatilidad: sobre estas ε, ARCH-LM da p = 2.4e−07 y
    Ljung–Box sobre ε² da p = 7.7e−06 (rechazo contundente), mientras que
    repitiendo el mismo PGD con dtfp_util salen p = 0.153 y p = 0.169 — no
    rechazan. El mazo A3 debe declarar sobre cuál de las dos habla.
    """
    df = fernald_tfp(refresh=refresh).set_index("date")
    a = (df["dtfp"] / 4.0).dropna().cumsum()
    t = np.arange(len(a), dtype=float)
    X = np.column_stack([np.ones_like(t), t, t ** 2])
    b, *_ = np.linalg.lstsq(X, a.to_numpy(), rcond=None)
    tendencia = pd.Series(X @ b, index=a.index)
    u = a - tendencia
    Xar = np.column_stack([np.ones(len(u) - 1), u.to_numpy()[:-1]])
    bar_, *_ = np.linalg.lstsq(Xar, u.to_numpy()[1:], rcond=None)
    eps = pd.Series(u.to_numpy()[1:] - Xar @ bar_, index=u.index[1:])
    return {"a": a, "tendencia": tendencia, "u": u, "eps": eps,
            "rho": float(bar_[1])}


_BKK_PAISES = ["USA", "CAN", "GBR", "DEU", "FRA", "ITA", "ESP", "NLD",
               "SWE", "JPN", "KOR", "AUS"]


def qna_bkk(*, refresh: bool = False) -> pd.DataFrame:
    """log_gdp_real y log_con_real (base L) para los 12 países BKK; cache CSV."""
    DATA.mkdir(exist_ok=True)
    cache = DATA / "oecd_qna_bkk.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    from puremacro.fetch.oecd_qna_expenditure import fetch_qna_expenditure
    raw = fetch_qna_expenditure(_BKK_PAISES, start_period="1995")
    if raw.empty:
        raise RuntimeError("fetch_qna_expenditure devolvió vacío (BKK)")
    df = raw[raw["variable"].isin(["log_gdp_real", "log_con_real"])].copy()
    df = df[["code", "date", "variable", "value"]].dropna(subset=["value"])
    df = df.sort_values(["code", "variable", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return df


_MARGEN_PAISES_QNA = ["MEX", "DEU", "ESP", "FRA", "JPN", "KOR"]


def qna_labor_margenes(*, refresh: bool = False) -> pd.DataFrame:
    """log_emp_qna y log_hours_qna por país (OCDE QNA); cache CSV.

    Sin ``refresh`` lee la caché tal cual (el vintage congelado del 22-jul,
    bajado con el ``fetch_qna_labor`` que puremacro retiró en 1.5.0). Con
    ``refresh`` usa ``puremacro.fetch.qna_labor``, que devuelve NIVELES
    (``emp`` en miles de personas, ``hours`` en millones de horas); aquí se
    pasan a logs con los nombres de siempre, de modo que el margen intensivo
    sigue siendo log H − log E y ``_margenes_shares`` no cambia. Se pide país
    por país (peticiones SDMX manejables y cacheables); un país que vuelve
    vacío se avisa y se omite, un error de red se propaga (``RedCerrada``).
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "oecd_qna_labor_margenes.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    from puremacro.fetch import qna_labor
    nombres = {"emp": "log_emp_qna", "hours": "log_hours_qna"}
    partes = []
    for code in _MARGEN_PAISES_QNA:
        sub = qna_labor([code], start="1995")
        sub = sub[sub["variable"].isin(nombres)].dropna(subset=["value"])
        sub = sub[sub["value"] > 0]
        if sub.empty:
            print(f"  [aviso] OCDE QNA sin datos laborales para {code}")
            continue
        sub = sub.assign(variable=sub["variable"].map(nombres),
                         value=np.log(sub["value"].astype(float)),
                         date=pd.to_datetime(sub["date"]))
        partes.append(sub[["code", "date", "variable", "value"]])
    if not partes:
        raise RuntimeError("sin datos laborales QNA para ningún país")
    df = pd.concat(partes, ignore_index=True)
    df = df.sort_values(["code", "variable", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return df


# ranura: tercio  usos: Slides02mav.tex (marco 8, «Debate: ¿dónde está el desempleo en la condición intratemporal?»)
def fig_urate_mex_usa(refresh: bool = False) -> None:
    """9. Desempleo trimestral SA de México y EUA, 2005–2025.

    Dibujo a ranura «tercio» (columna de 0.49 con la figura a .80): dos
    series con etiqueta directa, un pico anotado y sin título ni fuente (la
    lámina los lleva).
    """
    import matplotlib.dates as mdates

    df = urate_mex_usa(refresh=refresh)
    df = df[(df["date"] >= "2005-01-01") & (df["date"] <= "2025-12-31")]

    fig, ax = plt.subplots(figsize=LAMINA["tercio"], layout="constrained")
    etiquetas = {"USA": ("EUA", S1), "MEX": ("México", S2)}
    series = {}
    for code, (nombre, estilo) in etiquetas.items():
        sub = df[df["code"] == code].sort_values("date")
        ax.plot(sub["date"], sub["urate"], **{**estilo, "linewidth": 1.4})
        series[code] = sub.set_index("date")["urate"]

    # Etiquetas directas: EUA a la izquierda de su pico de 2009 (la subida
    # es casi vertical), México sobre su línea en 2013 (EUA pasa dos puntos
    # arriba).
    usa = series["USA"]
    p09 = usa.loc["2008-01-01":"2011-12-31"]
    ax.annotate("EUA", xy=(p09.idxmax(), p09.max()), xytext=(-3, 0),
                textcoords="offset points", color=TINTA, ha="right",
                va="center")
    t13 = pd.Timestamp("2013-01-01")
    ax.annotate("México", xy=(t13, float(series["MEX"].asof(t13))),
                xytext=(0, 3), textcoords="offset points",
                color=S2["color"], ha="center", va="bottom")
    pico = usa.loc["2020-01-01":"2020-12-31"]
    if not pico.empty:
        ax.annotate(f"2020Q2:\n{pico.max():.0f}% en EUA",
                    xy=(pico.idxmax(), pico.max()), xytext=(-6, -1),
                    textcoords="offset points", color=NOTA,
                    ha="right", va="top", arrowprops=FLECHA)

    ax.set_ylabel("% de la fuerza laboral")
    ax.set_xlim(pd.Timestamp("2004-07-01"), pd.Timestamp("2026-06-01"))
    ax.set_ylim(0, None)
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2005, 2015, 2025)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar(fig, "fig_urate_mex_usa.pdf")



# ranura: media_alta  usos: Slides02mav.tex (marco 18, «Ejercicio: ¿qué países viven en su SCB?»)
def fig_scb_participaciones(refresh: bool = False) -> None:
    """10. Participaciones reales C/Y e I/Y para MEX/USA/KOR/DEU desde 1995.

    Dos paneles APILADOS (C/Y arriba, I/Y abajo) a ranura «media_alta»: a
    media columna una fila de dos paneles dejaba 1.2 in por panel para
    cuatro series y treinta años. Etiquetas directas al final de cada línea,
    sin leyenda, sin título ni fuente.
    """
    import matplotlib.dates as mdates

    df = qna_scb(refresh=refresh)
    piv = df.pivot_table(index=["code", "date"], columns="variable",
                         values="value").reset_index()
    piv["share_c"] = 100.0 * np.exp(piv["log_con_real"] - piv["log_gdp_real"])
    piv["share_i"] = 100.0 * np.exp(piv["log_gfcf_real"] - piv["log_gdp_real"])

    estilos = {"USA": S1, "MEX": S2, "KOR": S3, "DEU": S4}  # escalera fija
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=LAMINA["media_alta"],
                                   sharex=True, layout="constrained")
    for ax, col, titulo in ((ax1, "share_c", "Consumo / PIB"),
                            (ax2, "share_i", "Inversión (FBCF) / PIB")):
        for code in ("USA", "MEX", "KOR", "DEU"):
            sub = piv[piv["code"] == code].sort_values("date")
            ax.plot(sub["date"], sub[col], label=code,
                    **{**estilos[code], "linewidth": 1.3})
        ax.set_title(titulo)
        ax.set_ylabel("% del PIB")
        ax.set_xlim(pd.Timestamp("1995-01-01"), pd.Timestamp("2026-06-01"))
    ax2.xaxis.set_major_locator(mdates.YearLocator(10))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in (ax1, ax2):
        etiquetar(ax, donde="fin", fuera=True)
    guardar(fig, "fig_scb_participaciones.pdf")



# ranura: media_alta  usos: Slides03mav.tex (marco 3, «Tres termómetros de π(s)»); Slides05mav.tex (marco 74, apéndice, incluida a dos_tercios)
def fig_termometros(refresh: bool = False) -> None:
    """11. JLN (h=1), EPU de EUA y VIX, cada uno en z-score, con recesiones.

    B&N: tres series superpuestas no se distinguen en fotocopia — small
    multiples 3×1 con eje x común; la coincidencia de los picos con las
    bandas de recesión se lee panel a panel. A ranura «media_alta» (tres
    tiras de 0.7 in); los títulos de panel nombran el termómetro, las
    bandas van anotadas en el primero.
    """
    import matplotlib.dates as mdates
    from matplotlib.ticker import MaxNLocator

    jln = serie_jln_usa(refresh=refresh)["h1"].dropna()
    epu = serie_epu_usa(refresh=refresh)
    vix = fred_series("VIXCLS", refresh=refresh).resample("MS").mean().dropna()

    def z(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / s.std()

    paneles = [
        ("Macro: JLN (h = 1)", z(jln)),
        ("Política económica: EPU", z(epu)),
        ("Financiera: VIX", z(vix)),
    ]
    ini, fin = jln.index.min(), pd.Timestamp("2026-06-01")
    fig, axes = plt.subplots(3, 1, figsize=LAMINA["media_alta"], sharex=True,
                             layout="constrained")
    for ax, (titulo, s) in zip(axes, paneles):
        sombrear_recesiones(ax, desde=ini, hasta=fin, refresh=refresh)
        ax.axhline(0.0, color=SPINE, lw=0.6, ls="-")
        ax.plot(s.index, s.values, color=TINTA, lw=0.8, ls="-")
        ax.set_title(titulo)
        ax.set_xlim(ini, fin)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    axes[1].set_ylabel("z (desv. est.)")
    axes[2].xaxis.set_major_locator(mdates.YearLocator(10))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    # Las bandas: una anotación en NOTA junto a la recesión de 1973–75, en
    # el panel del EPU (vacío antes de 1985).
    for a, b in tramos_recesion_nber(refresh=refresh):
        if a.year == 1973:
            y_mid = 0.5 * sum(axes[1].get_ylim())
            axes[1].annotate("recesiones\nNBER", xy=(b, y_mid),
                             xytext=(3, 0), textcoords="offset points",
                             color=NOTA, ha="left", va="center")
            break
    guardar(fig, "fig_termometros_incertidumbre.pdf")



_GAR_FECHAS = {
    "2006Q4 (expansión)": "2006-10-01",
    "2008Q4 (crisis financiera)": "2008-10-01",
    "2019Q4 (pre-COVID)": "2019-10-01",
}


# ranura: media; ejemplo alternativo. Slides03 usa graphs/nb/fig_gar_densidades.pdf.
def fig_gar_densidades(refresh: bool = False) -> None:
    """12. GaR a un trimestre: densidades condicionales skew-t en tres fechas.

    Estimación con la muestra completa, no un pronóstico histórico en tiempo
    real. El gráfico docente principal procede de T03_C y usa cuatro trimestres.

    A ranura «media»: la protagonista (2008Q4) en S1, las dos expansiones
    en S2/S3, fecha junto a cada pico, cola sombreada y anotada en NOTA.
    Sin título ni fuente (los lleva la lámina).
    """
    from puremacro.gar import fit_skewt_to_quantiles, qar, skewt_pdf

    g = fred_series("A191RL1Q225SBEA", refresh=refresh)
    nfci = fred_series("NFCI", refresh=refresh).resample("QS").mean()
    df = pd.concat({"g": g, "z": nfci}, axis=1).dropna()

    p = 4
    taus = (0.05, 0.25, 0.50, 0.75, 0.95)
    res = qar(df["g"].to_numpy(), quantiles=taus, horizons=(1,), p=p,
              controls=df["z"].to_numpy().reshape(-1, 1), n_boot=10,
              seed=20260722)

    y, zc = df["g"].to_numpy(), df["z"].to_numpy()
    cuantiles: dict[str, dict[float, float]] = {}
    for etiqueta, fecha in _GAR_FECHAS.items():
        i = df.index.get_loc(pd.Timestamp(fecha))
        # puremacro 5.3 includes contemporaneous growth: [1, g_t, ..., g_{t-p+1}, z_t].
        # The saved pre-5.x figure used g_{t-1}, ..., g_{t-p}; that shifts the
        # forecast information set and is no longer the fitted QAR design.
        x_row = np.array([1.0] + [y[i - l] for l in range(p)] + [zc[i]])
        qd = {}
        for _, row in res.iterrows():
            beta = np.array([row[f"beta{k}"] for k in range(p + 2)])
            qd[float(row["tau"])] = float(x_row @ beta)
        # Rearreglo: evita cruces de cuantiles (monotonía en tau).
        vals = np.sort([qd[t] for t in taus])
        cuantiles[etiqueta] = dict(zip(taus, vals))

    q08 = cuantiles["2008Q4 (crisis financiera)"][0.05]
    if not all(np.isfinite(list(q.values())).all() for q in cuantiles.values()):
        raise RuntimeError("La QAR produjo cuantiles no finitos")
    print("  [GaR] Q05 condicional por fecha:",
          {name: round(q[0.05], 3) for name, q in cuantiles.items()})

    xs = np.linspace(-16.0, 12.0, 600)
    # B&N: la protagonista (2008Q4) en S1 negro sólido; las dos expansiones
    # en S2/S3. Etiquetas directas de fecha en cada curva, sin leyenda.
    estilos = {"2006Q4 (expansión)": S2,
               "2008Q4 (crisis financiera)": S1,
               "2019Q4 (pre-COVID)": S3}
    densidades = {}
    for etiqueta, qd in cuantiles.items():
        ajuste = fit_skewt_to_quantiles(qd, maxiter=2000)
        densidades[etiqueta] = skewt_pdf(xs, ajuste.mu, ajuste.sigma,
                                         ajuste.alpha, ajuste.nu)

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    # La cola izquierda de 2008Q4 (más allá de su Q05), sombreada: ESE es
    # el mensaje de la figura.
    d08 = densidades["2008Q4 (crisis financiera)"]
    cola = xs <= q08
    ax.fill_between(xs[cola], 0.0, d08[cola], color=BANDA, linewidth=0,
                    zorder=1)
    for etiqueta, dens in densidades.items():
        ax.plot(xs, dens, zorder=3, **{**estilos[etiqueta], "linewidth": 1.4})

    # Fecha junto al pico de cada densidad; aire arriba para las dos
    # etiquetas de los picos altos.
    ymax = max(d.max() for d in densidades.values())
    ax.set_ylim(0, 1.30 * ymax)
    desplaza = {"2006Q4 (expansión)": (-4, 4, "right"),
                "2008Q4 (crisis financiera)": (2, 4, "right"),
                "2019Q4 (pre-COVID)": (4, 4, "left")}
    for etiqueta, dens in densidades.items():
        k = int(np.argmax(dens))
        dx, dy, ha = desplaza[etiqueta]
        fecha = etiqueta.split(" ", 1)[0]
        ax.annotate(fecha, xy=(xs[k], dens[k]),
                    xytext=(dx, dy), textcoords="offset points",
                    color=TINTA, ha=ha, va="bottom")

    ax.annotate(menos(f"Cola del 5%\nQ$_{{0.05}}$ = {q08:+.1f}%"),
                xy=(q08, 0.008), xytext=(xs.min() + 0.4, 0.65 * ymax),
                textcoords="data", color=NOTA, ha="left", va="bottom",
                arrowprops={**FLECHA, "shrinkB": 3})
    ax.set_xlabel("Crecimiento del PIB (% SAAR)")
    ax.set_ylabel("Densidad")
    ax.set_xlim(xs.min(), xs.max())
    guardar(fig, "fig_gar_densidades.pdf")



# ranura: media_baja  usos: Slides03mav.tex (marco 7, «Reestimar el PGD con la TFP de Fernald»)
def fig_pgd_fernald(refresh: bool = False) -> None:
    """13. PGD sobre la PTF de Fernald: nivel + tendencia | residuos AR(1).

    Dos tiras APILADAS a ranura «media_baja»: la lámina la incluye a .46 del
    ancho debajo de un Verbatim de doce líneas, así que el alto es lo que
    escasea. Etiquetas directas en el panel de nivel, ρ̂ y σ̂ anotados en
    NOTA en el de innovaciones; sin título ni fuente.
    """
    import matplotlib.dates as mdates
    from matplotlib.ticker import MaxNLocator

    pgd = pgd_fernald(refresh=refresh)
    a, tendencia, eps = pgd["a"], pgd["tendencia"], pgd["eps"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=LAMINA["media_baja"],
                                   sharex=True, layout="constrained")
    ax1.plot(a.index, a.values, **{**S1, "linewidth": 1.2})
    ax1.plot(tendencia.index, tendencia.values, **{**S2, "linewidth": 1.2})
    # La curva crece: arriba-izquierda y abajo-derecha están vacíos.
    t1 = pd.Timestamp("1985-01-01")
    ax1.annotate("nivel $a_t$", xy=(t1, float(a.asof(t1))), xytext=(-6, 6),
                 textcoords="offset points", color=TINTA, ha="right",
                 va="bottom")
    t2 = pd.Timestamp("1974-01-01")
    ax1.annotate("tendencia cuadrática", xy=(t2, float(tendencia.asof(t2))),
                 xytext=(6, -7), textcoords="offset points", color=TINTA,
                 ha="left", va="top")
    ax1.set_title("Nivel de la PTF y tendencia")
    ax1.set_ylabel("100·log")
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=3))

    ax2.axhline(0.0, color=SPINE, lw=0.6, ls="-")
    ax2.plot(eps.index, eps.values, color=TINTA, lw=0.7, ls="-")
    ax2.annotate(f"$\\hat\\rho$ = {pgd['rho']:.2f}, "
                 f"$\\hat\\sigma_\\varepsilon$ = {eps.std():.2f}",
                 xy=(0.5, 0.97), xycoords="axes fraction", color=NOTA,
                 ha="center", va="top")
    ax2.set_title("Innovaciones $\\hat\\varepsilon_t$ del AR(1)")
    ax2.set_ylabel("puntos de log")
    ax2.set_ylim(-3.6, 6.2)
    ax2.set_yticks([-3, 0, 3])
    ax2.set_xlim(pd.Timestamp("1947-01-01"), pd.Timestamp("2027-01-01"))
    ax2.xaxis.set_major_locator(mdates.YearLocator(20))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar(fig, "fig_pgd_fernald.pdf")



# ranura: dos_tercios  usos: Slides03mav.tex (marco 10, «Volatilidad condicional de la TFP: setenta, Gran Moderación y COVID»)
def fig_garch_sigma(refresh: bool = False) -> None:
    """14. σ_t de un GARCH(1,1) sobre las innovaciones del PGD de Fernald.

    A ranura «dos_tercios», sin título ni fuente: quedan las tres lecturas
    anotadas en NOTA (setenta, Gran Moderación, COVID).
    """
    import matplotlib.dates as mdates
    from puremacro.garch import garch11_fit

    try:
        eps = pgd_fernald(refresh=refresh)["eps"]
        origen = "fernald"
    except Exception as exc:  # noqa: BLE001 — plan B documentado
        print(f"  [aviso] PGD de Fernald falló ({exc}); "
              "uso el crecimiento del PIB")
        gdp = fred_series("GDPC1", refresh=refresh)
        eps = (100.0 * np.log(gdp).diff()).dropna()
        eps = eps - eps.mean()
        origen = "gdp"

    ajuste = garch11_fit(eps)
    if not ajuste.converged:
        raise RuntimeError("garch11_fit no convergió")
    sig = ajuste.sigma

    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    ax.plot(sig.index, sig.values, **{**S1, "linewidth": 1.2})

    i70 = sig.loc["1970-01-01":"1979-12-31"].idxmax()
    ax.annotate("años setenta:\nvolatilidad alta",
                xy=(i70, sig.loc[i70]), xytext=(10, 24),
                textcoords="offset points", color=NOTA,
                ha="left", va="bottom", arrowprops=FLECHA)
    icov = sig.loc["2020-01-01":"2021-12-31"].idxmax()
    ax.annotate("COVID", xy=(icov, sig.loc[icov]), xytext=(-24, -2),
                textcoords="offset points", color=NOTA,
                ha="right", va="top", arrowprops=FLECHA)
    gm_ini, gm_fin = pd.Timestamp("1984-01-01"), pd.Timestamp("2007-12-31")
    y_gm = float(sig.loc[gm_ini:gm_fin].min()) - 0.16
    ax.annotate("", xy=(gm_ini, y_gm), xytext=(gm_fin, y_gm),
                arrowprops={**FLECHA, "arrowstyle": "<->"})
    ax.annotate("Gran Moderación, 1984–2007",
                xy=(pd.Timestamp("1996-01-01"), y_gm), xytext=(0, -3),
                textcoords="offset points", color=NOTA,
                ha="center", va="top")

    ax.set_ylabel("$\\sigma_t$ (puntos de log por trimestre)")
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(mdates.YearLocator(10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar(fig, "fig_garch_sigma.pdf")



# ranura: media_alta  usos: Slides03mav.tex (marco 15, «Rouwenhorst replica ρ_a y σ_a exactamente — también con ρ_a=0.99»)
def fig_tauchen_vs_rouwenhorst(refresh: bool = False) -> None:
    """14b. Tauchen vs Rouwenhorst: momentos implícitos de la cadena (A3).

    Para ρ∈{0.90, 0.99} y S creciente, compara la σ incondicional implícita
    de cada cadena (estacionaria de Π) con la verdadera σ_ε/√(1−ρ²).
    Rouwenhorst la replica exactamente (Kopecky–Suen 2010); Tauchen (m=3)
    la distorsiona, y con ρ=0.99 y S=3 colapsa (toda la masa en el estado
    central). σ del choque normalizada a 1 (los cocientes son invariantes).

    Dibujo: dos paneles APILADOS (ρ = 0.90 arriba, 0.99 abajo) a ranura
    «media_alta», cada uno con su escala; a media columna una fila de dos
    dejaba 1.1 in por panel para las anotaciones. Etiquetas directas en el
    primero, lecturas en NOTA en el segundo; sin título ni fuente.
    """
    del refresh  # sin datos externos: figura de método
    from puremacro.vfi import rouwenhorst as pm_rouwenhorst
    from puremacro.vfi import tauchen as pm_tauchen

    def _momentos(grid: np.ndarray, P: np.ndarray) -> tuple[float, float]:
        """(sd incondicional, autocorrelación de orden 1) de la cadena."""
        w, V = np.linalg.eig(P.T)
        pi = np.real(V[:, np.argmin(np.abs(w - 1.0))])
        pi = pi / pi.sum()
        mu = float(pi @ grid)
        var = float(pi @ (grid - mu) ** 2)
        if var <= 0.0:
            return 0.0, np.nan
        cov = float(((pi[:, None] * P) * np.outer(grid - mu, grid - mu)).sum())
        return np.sqrt(var), cov / var

    Ss = np.array([3, 5, 7, 9, 11, 15, 21])
    rhos = (0.90, 0.99)

    fig, axes = plt.subplots(2, 1, figsize=LAMINA["media_alta"], sharex=True,
                             layout="constrained")
    for ax, rho in zip(axes, rhos):
        sd_true = 1.0 / np.sqrt(1.0 - rho ** 2)
        rt, rr = [], []
        rho_t7 = np.nan
        for S in Ss:
            g, P = pm_tauchen(int(S), rho, 1.0, 3.0)
            sd, r1 = _momentos(np.asarray(g), np.asarray(P))
            rt.append(sd / sd_true)
            if S == 7:
                rho_t7 = r1
            g, P = pm_rouwenhorst(int(S), rho, 1.0)
            sd, _ = _momentos(np.asarray(g), np.asarray(P))
            rr.append(sd / sd_true)
        ax.axhline(1.0, color=SPINE, lw=0.6, ls="-", zorder=1)
        ax.plot(Ss, rt, **{**S1, "linewidth": 1.3}, marker="o", markersize=3.2)
        ax.plot(Ss, rr, **{**S2, "linewidth": 1.3}, marker="s", markersize=3.2)
        ax.set_title(f"$\\rho_a = {rho:.2f}$")
        ax.set_ylabel("$\\hat\\sigma$ cadena / $\\sigma$")
        ax.set_xticks(Ss)
        if rho == 0.99:
            ax.set_ylim(-0.12, 1.62)
            # El texto arranca lejos del tramo (3,0)→(5,1.36), que con un
            # desplazamiento de 10 pt lo cruzaba por la mitad.
            ax.annotate("$S=3$: Tauchen colapsa\n(toda la masa en el centro)",
                        xy=(3, rt[0]), xytext=(26, 2),
                        textcoords="offset points", color=NOTA,
                        ha="left", va="bottom", arrowprops=FLECHA)
            ax.annotate(menos(f"$S=7$: $\\hat\\rho$ implícita {rho_t7:.4f}"),
                        xy=(7, rt[list(Ss).index(7)]), xytext=(8, 9),
                        textcoords="offset points", color=NOTA,
                        ha="left", va="bottom", arrowprops=FLECHA)
        else:
            ax.set_ylim(0.93, 1.36)
            ax.annotate("Tauchen ($m=3$)", xy=(9, rt[3]), xytext=(4, 4),
                        textcoords="offset points", color=TINTA,
                        ha="left", va="bottom")
            ax.annotate("Rouwenhorst", xy=(9, rr[3]), xytext=(4, -4),
                        textcoords="offset points", color=S2["color"],
                        ha="left", va="top")
    axes[1].set_xlabel("Número de estados $S$")
    guardar(fig, "fig_tauchen_vs_rouwenhorst.pdf")



def _bkk_matrices(refresh: bool = False):
    """Matrices de correlación por pares de 100·Δlog Y y 100·Δlog C (BKK).

    Devuelve ``(matrices, solapes, cortos)`` donde ``matrices`` mapea el
    título del panel a ``(R, media)``. Compartido por la figura-matriz y por
    su versión resumen, para que ambas cuenten exactamente el mismo número.
    """
    df = qna_bkk(refresh=refresh)

    matrices = {}
    solapes: list[int] = []
    cortos: set[str] = set()
    for var, titulo in (("log_gdp_real", "100·Δlog Y"),
                        ("log_con_real", "100·Δlog C")):
        ancho = df[df["variable"] == var].pivot_table(
            index="date", columns="code", values="value")
        ancho = ancho[[c for c in _BKK_PAISES if c in ancho.columns]]
        g = (100.0 * ancho.diff()).loc["1995-04-01":"2019-12-31"]
        # La ventana es NOMINALMENTE 1995Q2–2019Q4, pero no todos los países
        # la tienen completa: se declara el solape efectivo por pares.
        obs = g.notna().astype(int)
        par = obs.T.dot(obs).to_numpy()
        fuera = par[~np.eye(len(par), dtype=bool)]
        solapes += [int(fuera.min()), int(fuera.max())]
        cortos |= {c for c in g.columns
                   if int(obs[c].sum()) < int(obs.sum().max())}
        R = g.corr(min_periods=40)
        media = float(R.where(~np.eye(len(R), dtype=bool)).stack().mean())
        matrices[titulo] = (R, media)

    m_y = matrices["100·Δlog Y"][1]
    m_c = matrices["100·Δlog C"][1]
    if not m_c < m_y:
        raise RuntimeError(
            f"la anomalía exige corr media C < Y; salió C={m_c:.2f}, "
            f"Y={m_y:.2f}")
    return matrices, solapes, cortos


# ranura: completa  usos: ningún mazo (matriz de apéndice / consulta; la lámina usa fig_bkk_anomalia_resumen)
def fig_bkk_quantity_anomaly(refresh: bool = False) -> None:
    """15. Anomalía cuantitativa BKK: corr(C) < corr(Y) entre países.

    Es la matriz COMPLETA (12×12 en dos paneles = 288 celdas): densa para
    proyectar. Para el cuerpo de la lámina existe la versión resumen
    ``fig_bkk_anomalia_resumen`` (nube de las 66 correlaciones por par +
    su media); esta matriz es material de apéndice / consulta. Se dibuja a
    ranura «completa» (todo el cuerpo de una lámina, sin texto); las cifras
    de las celdas van a 6 pt porque a 8.5 no caben cuatro caracteres
    («−.03») en una celda de 0.2 in.
    """
    matrices, _solapes, _cortos = _bkk_matrices(refresh=refresh)

    fig, axes = plt.subplots(1, 2, figsize=LAMINA["completa"],
                             layout="constrained")
    for ax, (titulo, (R, media)) in zip(axes, matrices.items()):
        M = R.to_numpy()
        # B&N: mav_seq (−1 = tarjeta, 1 = tinta), sin colorbar — el valor va
        # anotado en cada celda con tinta o tarjeta según el fondo.
        ax.imshow(M, vmin=-1.0, vmax=1.0, cmap="mav_seq",
                  interpolation="nearest")
        anotar_celdas(ax, M, cmap="mav_seq", fontsize=6.0)
        ax.set_title(f"{titulo}, corr. media {media:.2f}")
        ax.set_xticks(range(len(R)), R.columns, rotation=90)
        ax.set_yticks(range(len(R)), R.index)
        ax.tick_params(length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    guardar(fig, "fig_bkk_quantity_anomaly.pdf")



# ranura: media  usos: Slides03mav.tex (marco 24, «La revelación: en los datos gana el producto, 0.40 vs 0.21»)
def fig_bkk_anomalia_resumen(refresh: bool = False) -> None:
    """15b. Versión RESUMEN de la anomalía BKK, legible en proyección.

    La matriz 12×12 en dos paneles son 288 celdas: al reducirla al ancho de
    una lámina las cifras quedan en ~4 pt y no se leen desde el fondo del
    aula. Aquí se grafica LA MISMA información que hace falta para el
    argumento: las 66 correlaciones por par de cada variable como nube, con
    su media marcada. El mensaje (corr media de C por debajo de la de Y) se
    lee de un vistazo; la matriz completa queda como apéndice.

    Comparte ``_bkk_matrices`` con la figura-matriz: los dos números que
    anotan las medias son exactamente los que anotan los paneles de la
    matriz. A ranura «media», sin título ni fuente.
    """
    matrices, _solapes, _cortos = _bkk_matrices(refresh=refresh)

    rng = np.random.default_rng(20260811)
    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    for x, (titulo, (R, media)) in enumerate(matrices.items()):
        M = R.to_numpy()
        iu = np.triu_indices_from(M, k=1)
        pares = M[iu]
        pares = pares[np.isfinite(pares)]
        ax.scatter(x + rng.uniform(-0.13, 0.13, pares.size), pares,
                   s=9, facecolors="none", edgecolors=NOTA,
                   linewidths=0.7, zorder=2)
        ax.plot([x - 0.30, x + 0.30], [media, media], color=TINTA,
                lw=1.8, ls="-", zorder=3, solid_capstyle="butt")
        ax.annotate(f"media\n{media:.2f}", xy=(x + 0.32, media),
                    xytext=(1, 0), textcoords="offset points",
                    color=TINTA, ha="left", va="center")

    ax.axhline(0.0, color=SPINE, lw=0.6, ls="-", zorder=1)
    ax.set_xticks(range(len(matrices)),
                  ["Producto\n100·Δlog Y", "Consumo\n100·Δlog C"])
    ax.set_xlim(-0.5, len(matrices) - 0.15)
    ax.set_ylim(-0.25, 0.85)
    ax.set_ylabel("Correlación por par de países")
    ax.grid(axis="x", visible=False)
    guardar(fig, "fig_bkk_anomalia_resumen.pdf")



# ranura: media  usos: Slides03mav.tex (marco 25, «¿Dónde están los mercados Arrow–Debreu? …»); Slides05mav.tex (marco 72, apéndice, incluida a tercio)
def fig_shimer_f_s(refresh: bool = False) -> None:
    """16. Tasas de encuentro f y separación s (Shimer) con recesiones.

    NOTA: se inspeccionó puremacro.labor_flows.transitions_from_shimer
    (que solo usa UNRATE), pero su aproximación 2 estados con flujos NETOS
    produce f_t ≈ 0 en la mayoría de los meses (cuando u sube, f se trunca
    a cero) y un pico espurio en 2020 — sin las propiedades cíclicas
    documentadas. Aquí se calcula el estimador estándar de Shimer (2012)
    con desempleo de corta duración: f_t = 1 − (U_{t+1} − U^s_{t+1})/U_t y
    s_t = U^s_{t+1}/E_t, con el ajuste ×1.1 a U^s desde el rediseño de la
    CPS en 1994.

    Dibujo: dos tiras apiladas a ranura «media»; títulos de panel con el
    nombre de cada tasa, bandas NBER anotadas en NOTA; sin título ni fuente.
    """
    import matplotlib.dates as mdates
    from matplotlib.ticker import MaxNLocator

    U = fred_series("UNEMPLOY", refresh=refresh)   # desempleados (miles)
    Us = fred_series("UEMPLT5", refresh=refresh)   # < 5 semanas (miles)
    E = fred_series("CE16OV", refresh=refresh)     # ocupados (miles)
    Us = Us.copy()
    Us.loc["1994-01-01":] = 1.1 * Us.loc["1994-01-01":]  # rediseño CPS

    f_m = (1.0 - (U.shift(-1) - Us.shift(-1)) / U).clip(0.0, 1.0)
    s_m = (Us.shift(-1) / E).clip(0.0, 1.0)
    # Promedios trimestrales de las tasas mensuales (presentación de Shimer).
    f_q = f_m.resample("QS").mean().dropna()
    s_q = s_m.resample("QS").mean().dropna()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=LAMINA["media"], sharex=True,
                                   layout="constrained")
    ini, fin = f_q.index.min(), f_q.index.max()
    for ax in (ax1, ax2):
        sombrear_recesiones(ax, desde=ini, hasta=fin, refresh=refresh)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.set_ylabel("prob. mensual")
    ax1.plot(f_q.index, f_q.values, color=TINTA, lw=0.9, ls="-")
    ax1.set_title("Tasa de encuentro $f_t$ (U→E)")
    ax2.plot(s_q.index, s_q.values, color=TINTA, lw=0.9, ls="-")
    ax2.set_title("Tasa de separación $s_t$ (E→U)")
    ax2.set_xlim(ini, fin + pd.Timedelta(days=200))
    ax2.xaxis.set_major_locator(mdates.YearLocator(20))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    # Las bandas: anotadas en NOTA en el panel de f, pegadas a la recesión
    # de 2001 por la izquierda (desde 1970 f no vuelve a 0.6).
    for a, b in tramos_recesion_nber(refresh=refresh):
        if a.year == 2001:
            ax1.annotate("recesiones NBER", xy=(a, float(f_q.max())),
                         xytext=(-3, 0), textcoords="offset points",
                         color=NOTA, ha="right", va="top")
            break
    guardar(fig, "fig_shimer_f_s.pdf")



# ranura: dos_tercios  usos: Slides04mav.tex (marco 4, «El ciclo lo puede fabricar el azar: una media móvil de ruido basta»)
def fig_slutsky(refresh: bool = False) -> None:
    """17. Slutsky: ¿media móvil de ruido blanco o ciclo del PIB?

    DELIBERADAMENTE sin etiquetas identificatorias — el juego en clase es
    adivinar cuál panel es cuál. La clave NO se puede leer en el código
    (``panel_ruido`` sale del RNG tras consumir n+7 normales), así que se
    IMPRIME al generar la figura: la línea «[clave Slutsky] …» de la
    consola es la única fuente, y hay que copiarla a la nota de instructor
    de Slides04mav (frame del acertijo) cada vez que cambie el paquete de
    datos. Con el paquete congelado de 2026: el ruido es el Panel B.

    DIBUJO: dos paneles «Panel A» / «Panel B» a ranura «dos_tercios», sin
    suptitle ni nota de fuente (la lámina lleva la pregunta y la ficha).
    """
    gdp = fred_series("GDPC1", refresh=refresh)
    y = 100.0 * np.log(gdp)
    cyc_arr, _ = hamilton_filter(y, 8, 4)
    ciclo = pd.Series(cyc_arr, index=y.index).dropna()
    ciclo = ciclo.loc["1960-01-01":"2019-12-31"]
    n = len(ciclo)

    rng = np.random.default_rng(20260722)
    ruido = pd.Series(rng.standard_normal(n + 7)).rolling(8).mean().dropna()
    ruido = ruido * (ciclo.std() / ruido.std())
    ruido = ruido.reset_index(drop=True)

    # El orden de los paneles también sale del RNG (tras simular el ruido).
    panel_ruido = "A" if rng.integers(0, 2) == 1 else "B"
    print(f"  [clave Slutsky] el ruido es el Panel {panel_ruido}; "
          f"el ciclo del PIB es el Panel "
          f"{'B' if panel_ruido == 'A' else 'A'}")
    series = {"A": None, "B": None}
    series[panel_ruido] = ruido.to_numpy()
    series["B" if panel_ruido == "A" else "A"] = ciclo.to_numpy()

    lim = 1.12 * max(np.abs(series["A"]).max(), np.abs(series["B"]).max())
    fig, axes = plt.subplots(1, 2, figsize=LAMINA["dos_tercios"], sharey=True,
                             layout="constrained")
    for ax, nombre in zip(axes, ("A", "B")):
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-")
        ax.plot(np.arange(n), series[nombre], color=TINTA, ls="-", lw=0.9)
        ax.set_title(f"Panel {nombre}")
        ax.set_xlabel("Trimestre")
        ax.set_xlim(0, n - 1)
        ax.set_ylim(-lim, lim)
    axes[0].set_ylabel("Desviación (%)")
    guardar(fig, "fig_slutsky_ruido_vs_ciclo.pdf")



def _margenes_shares(refresh: bool = False) -> pd.DataFrame:
    """Participaciones var(Δlog E), var(Δlog H/E) y 2cov en var(Δlog H).

    OCDE QNA para MEX/DEU/ESP/FRA (JPN sin datos; KOR solo empleo). EUA no
    reporta horas/empleo en la QNA de la OCDE: se completa con BLS vía FRED
    (AWHI = horas agregadas, USPRIV = empleo privado), 1995Q2 en adelante
    para ser comparable. Muestra completa por país (incluye COVID).

    ADVERTENCIA DE MEDICIÓN (EUA): AWHI es el índice de horas agregadas de
    los trabajadores de PRODUCCIÓN Y NO SUPERVISORES del CES (arranca en
    1964; el de todos los asalariados empieza en 2006), mientras que USPRIV
    es el empleo privado TOTAL. Como las poblaciones no coinciden, para EUA
    Δlog H − Δlog E no es sólo el margen intensivo: incorpora un término de
    composición (empleo de producción menos empleo total). Se conserva la
    pareja AWHI/USPRIV por longitud de muestra y se declara en la nota al
    pie de la figura; la alternativa homogénea sería AWHAETP × CES0500000001
    desde 2006, que dejaría a EUA con la mitad de la muestra.
    """
    filas = []

    lab = qna_labor_margenes(refresh=refresh)
    for code in _MARGEN_PAISES_QNA:
        sub = lab[lab["code"] == code].pivot_table(
            index="date", columns="variable", values="value")
        if ("log_emp_qna" not in sub.columns
                or "log_hours_qna" not in sub.columns):
            print(f"  [aviso] {code} sin horas o empleo en la QNA — omitido")
            continue
        sub = sub.dropna()
        gE = 100.0 * sub["log_emp_qna"].diff()
        gH = 100.0 * sub["log_hours_qna"].diff()
        d = pd.concat({"gE": gE, "gH": gH}, axis=1).dropna()
        gh = d["gH"] - d["gE"]
        vH = d["gH"].var()
        filas.append({
            "code": code, "desde": d.index.min().year,
            "var_e": d["gE"].var() / vH, "var_h": gh.var() / vH,
            "cov2": 2.0 * d["gE"].cov(gh) / vH,
        })

    # EUA vía FRED (AWHI/USPRIV), recortado a 1995Q2+ por comparabilidad.
    awhi = fred_series("AWHI", refresh=refresh).resample("QS").mean()
    priv = fred_series("USPRIV", refresh=refresh).resample("QS").mean()
    d = pd.concat({"H": awhi, "E": priv}, axis=1).dropna()
    gH = 100.0 * np.log(d["H"]).diff()
    gE = 100.0 * np.log(d["E"]).diff()
    dd = pd.concat({"gE": gE, "gH": gH}, axis=1).dropna().loc["1995-04-01":]
    gh = dd["gH"] - dd["gE"]
    vH = dd["gH"].var()
    filas.append({
        "code": "USA", "desde": dd.index.min().year,
        "var_e": dd["gE"].var() / vH, "var_h": gh.var() / vH,
        "cov2": 2.0 * dd["gE"].cov(gh) / vH,
    })

    orden = ["USA", "MEX", "DEU", "ESP", "FRA", "JPN", "KOR"]
    df = pd.DataFrame(filas)
    df["orden"] = df["code"].map({c: k for k, c in enumerate(orden)})
    return df.sort_values("orden").reset_index(drop=True)


# ranura: media  usos: Slides01mav.tex (marco 31, «El ajuste del trabajo en el ciclo…»), Slides04mav.tex (marco 26, «El margen extensivo domina…»)
def fig_margen_extensivo_intensivo(refresh: bool = False) -> None:
    """18. Margen extensivo vs intensivo: var(Δlog H) por países.

    Guardada con DOS nombres (A4 y B1 la citan distinto):
    fig_margen_extensivo_intensivo.pdf y fig_margen_intensivo_extensivo.pdf.

    DIBUJO: barras apiladas a ranura «media»; los tres componentes se
    nombran con texto junto a los segmentos de la última barra (sin
    leyenda), y sin título ni nota de fuente: el mensaje y la ficha de
    medición de EUA (AWHI/USPRIV) van en la lámina.
    """
    df = _margenes_shares(refresh=refresh)

    x = np.arange(len(df))
    ancho = 0.62
    # La muestra va en el rótulo del eje («desde 1995; MEX desde 2005»), no
    # en las marcas: a tamaño de ranura dos líneas por país se montan.
    moda = int(df["desde"].mode().iloc[0])
    otras = [f"{c} desde {int(y)}" for c, y in zip(df["code"], df["desde"])
             if int(y) != moda]
    muestra = f"desde {moda}" + ("; " + ", ".join(otras) if otras else "")
    componentes = [("var_e", "empleo"),
                   ("var_h", "horas por\ntrabajador"),
                   ("cov2", "2·cov")]

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    base_pos = np.zeros(len(df))
    base_neg = np.zeros(len(df))
    segmentos = []
    for (col, nombre), color, hatch in zip(componentes, BARRA_COLORES,
                                           BARRA_HATCH):
        v = df[col].to_numpy()
        base = np.where(v >= 0, base_pos, base_neg)
        ax.bar(x, v, ancho, bottom=base, color=color, hatch=hatch,
               linewidth=0)
        segmentos.append((nombre, base.copy(), v.copy()))
        base_pos = base_pos + np.clip(v, 0, None)
        base_neg = base_neg + np.clip(v, None, 0)

    ax.axhline(0.0, color=SPINE, lw=0.8, ls="-")
    ax.axhline(1.0, color=SPINE, lw=0.8, ls=(0, (1.5, 2.5)))
    # Etiquetas directas: cada componente, junto a su segmento en la última
    # barra (a la derecha del eje, donde no hay barras).
    k = len(df) - 1
    for nombre, base, v in segmentos:
        yc = base[k] + v[k] / 2.0
        ax.annotate(nombre, xy=(x[k] + ancho / 2.0, yc), xytext=(3, 0),
                    textcoords="offset points", color=TEXTO, ha="left",
                    va="center", linespacing=1.05)
    ax.set_xticks(x, list(df["code"]))
    ax.set_xlim(-0.55, len(df) - 1 + ancho / 2.0 + 1.35)
    ax.set_xlabel(muestra)
    ax.set_ylabel("Participación en var(Δlog H)")
    ax.grid(axis="x", visible=False)
    guardar(fig, "fig_margen_extensivo_intensivo.pdf",
            "fig_margen_intensivo_extensivo.pdf")



# ranura: dos_tercios  usos: Slides04mav.tex (marco 67, «Apéndice: la inversión que se vuelve intangible»)
def fig_ip_share_pnfi(refresh: bool = False) -> None:
    """19. Participación de la propiedad intelectual en la PNFI, 1947–hoy.

    DIBUJO: un panel a ranura «dos_tercios», sin título ni fuente; el
    primer y el último dato van anotados sobre la línea.
    """
    ip = fred_series("Y001RC1Q027SBEA", refresh=refresh)
    pnfi = fred_series("PNFI", refresh=refresh)
    share = (100.0 * ip / pnfi).dropna()

    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    ax.plot(share.index, share.values, **S1)
    ax.annotate(
        f"{share.index[-1].year}Q{share.index[-1].quarter}: "
        f"{share.iloc[-1]:.0f}%",
        xy=(share.index[-1], share.iloc[-1]), xytext=(0, 5),
        textcoords="offset points", color=TINTA, ha="right", va="bottom")
    ax.annotate(f"{share.index[0].year}: {share.iloc[0]:.0f}%",
                xy=(share.index[0], share.iloc[0]), xytext=(6, 26),
                textcoords="offset points", color=NOTA, arrowprops=FLECHA)
    ax.annotate("software, I+D y originales\nartísticos", xy=(0.03, 0.96),
                xycoords="axes fraction", color=NOTA, va="top",
                linespacing=1.05)
    ax.set_ylabel("% de la inversión fija\nno residencial")
    ax.set_ylim(0, 1.16 * share.max())
    guardar(fig, "fig_ip_share_pnfi.pdf")



# ranura: dos_tercios  usos: Slides04mav.tex (marco 48, «Los datos: proyección local de la producción industrial ante un choque de EPU»)
def fig_lp_epu_indpro(refresh: bool = False) -> None:
    """20. LP: ciclo de la producción industrial ante una innovación de EPU.

    Nota: con horizontes 0–12 solo se ve la caída; el rebote a la Bloom
    aparece al extender a 0–24 meses (el resultado es sobre el ciclo de
    Hamilton, como el detrending HP de Bloom 2009).

    DIBUJO: un panel a ranura «dos_tercios», sin título ni fuente; «caída»,
    «rebote» y la banda se anotan en el propio eje.
    """
    from puremacro.lp.jorda import lp_hac
    from puremacro.uncertainty.lp_long import derive_innovation_shock

    epu = serie_epu_usa(refresh=refresh)
    panel = pd.DataFrame({"code": "USA", "date": epu.index,
                          "variable": "epu_m", "value": epu.values})
    choque = derive_innovation_shock(panel, "epu_m")
    sh = choque.set_index("date")["value"]

    ind = 100.0 * np.log(fred_series("INDPRO", refresh=refresh))
    cyc_arr, _ = hamilton_filter(ind, 24, 12)  # h=24, p=12 (mensual)
    ciclo = pd.Series(cyc_arr, index=ind.index)

    df = pd.concat({"ciclo": ciclo, "sh": sh}, axis=1).dropna()
    df = df.loc["1985-01-01":"2019-12-31"]  # pre-COVID, a la Bloom
    irf = lp_hac(df, "ciclo", "sh", horizons=range(0, 25), n_lags=6)

    trough = irf["beta"].min()
    if not (trough < -0.4 and irf["beta"].iloc[-1] > trough + 0.3):
        raise RuntimeError(
            "se esperaba caída y rebote a la Bloom; salió trough "
            f"{trough:+.2f} y h=24 {irf['beta'].iloc[-1]:+.2f}")

    hs = irf["h"].to_numpy()
    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    ax.fill_between(hs, irf["lo"], irf["hi"], color=BANDA, linewidth=0,
                    zorder=1)
    ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
    ax.plot(hs, irf["beta"], marker="o", ms=3, zorder=3, **S1)

    i_min = int(irf["beta"].idxmin())
    ax.annotate("caída", xy=(hs[i_min], irf["beta"].iloc[i_min]),
                xytext=(-4, -18), textcoords="offset points", color=NOTA,
                ha="center", arrowprops=FLECHA)
    ax.annotate("rebote", xy=(hs[-1], irf["beta"].iloc[-1]),
                xytext=(-16, 20), textcoords="offset points", color=NOTA,
                arrowprops=FLECHA)
    ax.annotate("banda HAC 90%", xy=(0.03, 0.05), xycoords="axes fraction",
                color=NOTA, va="bottom")

    ax.set_xlabel("Meses tras el choque")
    ax.set_ylabel("Producción industrial, ciclo (%)")
    ax.set_xlim(hs[0] - 0.5, hs[-1] + 0.5)
    guardar(fig, "fig_lp_epu_indpro.pdf")



def fig_bbui_vs_epu(refresh: bool = False) -> None:
    """21. (Opcional) Índice Beige Book (bbui) vs EPU oficial desde 1990.

    Requiere un corpus local del Beige Book en
    data_curso/beige_book_corpus.csv (columnas date, district, section,
    text, source_url, metadata — el formato de iter_beige_book). El
    scraping de ~250 comunicados + PDFs del FOMC excede el presupuesto de
    esta tanda y es, además, el mini-proyecto de A3: los alumnos lo harán.

    DIBUJO: un panel a ranura «media»; las dos series llevan etiqueta
    directa (sin leyenda) y no hay título ni nota de fuente: el mensaje y
    la procedencia (Beige Book de la Fed puntuado con
    puremacro.narrative.bbui; EPU de Baker–Bloom–Davis) van en la lámina.
    No se puede comprobar en pantalla mientras falte el corpus.
    """
    corpus = DATA / "beige_book_corpus.csv"
    if not corpus.exists():
        raise RuntimeError(
            "sin corpus local del Beige Book "
            f"({corpus.name}); el scraping es largo y es el mini-proyecto "
            "de A3 — figura omitida a propósito")
    from puremacro.narrative import bbui

    registros = pd.read_csv(corpus)
    indice = bbui(registros, level="national")
    serie_bb = getattr(indice, "series", indice)
    if isinstance(serie_bb, pd.DataFrame):
        serie_bb = serie_bb.iloc[:, 0]
    serie_bb = serie_bb.loc["1990-01-01":]

    epu = serie_epu_usa(refresh=refresh).loc["1990-01-01":]
    epu_q = epu.resample("QS").mean()
    z = lambda s: (s - s.mean()) / s.std()  # noqa: E731

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    ax.axhline(0.0, color=SPINE, lw=0.8)
    # Protagonista (bbui, el índice propio) en S1; el EPU oficial en S2.
    # Nombres cortos: a 2.65 in la etiqueta directa se escribe sobre la
    # propia serie y «Índice Beige Book (bbui)» no cabría.
    ax.plot(serie_bb.index, z(serie_bb).values, label="bbui", **S1)
    ax.plot(epu_q.index, z(epu_q).values, label="EPU", **S2)
    ax.set_ylabel("z-score")
    etiquetar(ax, donde="auto")
    guardar(fig, "fig_bbui_vs_epu.pdf")


# ===========================================================================
# Tanda 3 — datos (figuras pendientes de los mazos B1 y B2)
# ===========================================================================
_OECD_LFS_MEX_URL = (
    "https://sdmx.oecd.org/public/rest/data/DSD_LFS@DF_IALFS_INDIC/"
    "MEX.LF+WAP.PS..Y._T.Y_GE15._Z.{freq}"
    "?format=csvfilewithlabels&startPeriod=2015-01")


def prate_mex_oecd(*, refresh: bool = False) -> tuple[pd.Series, str]:
    """Tasa de participación de MEX (15+, total, SA) vía OCDE LFS.

    Intenta mensual y cae a trimestral: sondeado (jul. 2026), la OCDE solo
    publica MEX en Q y A dentro de DSD_LFS@DF_IALFS_INDIC. El SDMX-CSV
    crudo se cachea y se re-lee con fetch_oecd_lfs_panel(csv_path=...):
    la plantilla de clave interna de puremacro no casa con el orden de
    dimensiones vigente del dataflow (404), pero su reshape sí sirve
    (prate = lf/wa con MEASURE=LF y WAP en personas).

    Devuelve (serie en %, "M" o "Q").
    """
    DATA.mkdir(exist_ok=True)
    from puremacro.fetch.labor import fetch_oecd_lfs_panel
    for freq in ("M", "Q"):
        cache = DATA / f"oecd_lfs_mex_prate_{freq}.csv"
        if not cache.exists() or refresh:
            try:
                raw = _http_get(_OECD_LFS_MEX_URL.format(freq=freq),
                                timeout=60.0, tries=1)
            except Exception:  # noqa: BLE001 — 404 NoRecordsFound en M
                continue
            if not raw.startswith(b"STRUCTURE"):
                continue
            cache.write_bytes(raw)
            print(f"  [descargado] {cache.name}")
        panel = fetch_oecd_lfs_panel(frequency=freq, csv_path=cache)
        sub = panel[(panel["sex"] == "_T") & (panel["age"] == "Y_GE15")]
        s = sub.set_index("date")["prate"].dropna().sort_index()
        if len(s):
            return 100.0 * s, freq
    raise RuntimeError("sin prate de MEX en la OCDE LFS (ni M ni Q)")


def flujos_cps(*, refresh: bool = False) -> pd.DataFrame:
    """p_UE y p_EU mensuales desde los flujos brutos de la CPS (LNS17*).

    Las 8 series de flujos y los 3 stocks se bajan una a una de FRED
    (cache CSV individual vía fred_series). El flujo NN no se publica:
    se construye como residuo N_{t-1} − NE_t − NU_t (receta del docstring
    de puremacro.labor_flows) y transitions_from_cps_flows renormaliza
    las filas de la matriz de transición.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "cps_transiciones_mensuales.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")
    from puremacro.labor_flows import (CPS_FLOW_SERIES, CPS_STOCK_SERIES,
                                       transitions_from_cps_flows)
    flows = pd.DataFrame({k: fred_series(sid, refresh=refresh)
                          for k, sid in CPS_FLOW_SERIES.items()})
    stocks = pd.DataFrame({k: fred_series(sid, refresh=refresh)
                           for k, sid in CPS_STOCK_SERIES.items()})
    flows["NN"] = stocks["N"].shift(1) - flows["NE"] - flows["NU"]
    panel = transitions_from_cps_flows(flows.dropna(), stocks)
    out = panel.monthly[["p_UE", "p_EU"]].dropna()
    if not out["p_UE"].mean() > 5.0 * out["p_EU"].mean():
        raise RuntimeError(
            "p_UE debería ser un orden de magnitud mayor que p_EU; "
            f"salió {out['p_UE'].mean():.3f} vs {out['p_EU'].mean():.3f}")
    out.index.name = "date"
    out.reset_index().to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return out


# País → emergente (True) / avanzado (False), para el asterisco de la
# figura AG. Clasificación estándar (FMI/MSCI) de los miembros OCDE con
# QNA trimestral utilizable desde ~1995.
_AG_PAISES: dict[str, bool] = {
    "MEX": True, "TUR": True, "CHL": True, "COL": True, "CRI": True,
    "POL": True, "HUN": True,
    "USA": False, "CAN": False, "GBR": False, "DEU": False, "FRA": False,
    "ITA": False, "ESP": False, "NLD": False, "SWE": False, "JPN": False,
    "KOR": False, "AUS": False, "PRT": False, "GRC": False,
}


def qna_ag_hogares(*, refresh: bool = False) -> pd.DataFrame:
    """Consumo de HOGARES (P3, sector S1M) y PIB (B1GQ, S1) en log-niveles.

    Aguiar–Gopinath usan consumo privado: aquí S1M (hogares + ISFLSH),
    más limpio que restar el consumo público del total. fetch_qna_expenditure
    solo trae P3 de S1/S13, así que se pide directo por SDMX con la misma
    clave de 13 dimensiones que usa qna_kaldor. PRICE_BASE: L si existe,
    si no Q (MEX). Cachea data_curso/oecd_qna_ag_hogares.csv.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "oecd_qna_ag_hogares.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    from puremacro.fetch._oecd_sdmx import get_sdmx_csv
    paises = sorted(_AG_PAISES)
    partes = []
    for i in range(0, len(paises), 8):
        chunk = "+".join(paises[i:i + 8])
        for trans, sector, var in (("P3", "S1M", "log_conh_real"),
                                   ("B1GQ", "S1", "log_gdp_real")):
            # 13 dims: FREQ.ADJUSTMENT.REF_AREA.SECTOR.COUNTERPART_SECTOR.
            # TRANSACTION.INSTR_ASSET.ACTIVITY.EXPENDITURE.UNIT_MEASURE.
            # PRICE_BASE.TRANSFORMATION.TABLE_IDENTIFIER
            key = ".".join(["Q", "Y", chunk, sector, "", trans,
                            "", "", "", "XDC", "", "", ""])
            raw = get_sdmx_csv(
                "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR,",
                key, "1994")
            if raw.empty:
                continue
            raw = raw.copy()
            raw["variable"] = var
            partes.append(raw)
    if not partes:
        raise RuntimeError("OCDE QNA no devolvió nada para la figura AG")
    crudo = pd.concat(partes, ignore_index=True)

    filas = []
    for code in paises:
        for var in ("log_conh_real", "log_gdp_real"):
            sub = crudo[(crudo["REF_AREA"] == code)
                        & (crudo["variable"] == var)]
            bases = set(sub["PRICE_BASE"])
            pb = "L" if "L" in bases else ("Q" if "Q" in bases else None)
            if pb is None:
                print(f"  [aviso] {code}/{var} sin volúmenes (L ni Q)")
                continue
            sub = (sub[sub["PRICE_BASE"] == pb]
                   .sort_values("TIME_PERIOD")
                   .drop_duplicates("TIME_PERIOD"))
            fechas = pd.PeriodIndex(sub["TIME_PERIOD"].astype(str),
                                    freq="Q").to_timestamp(how="start")
            vals = np.log(pd.to_numeric(sub["OBS_VALUE"], errors="coerce"))
            filas.append(pd.DataFrame({
                "code": code, "date": fechas, "variable": var,
                "value": vals.to_numpy(), "price_base": pb}))
    df = pd.concat(filas, ignore_index=True).dropna(subset=["value"])
    df = df.sort_values(["code", "variable", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return df


# --- OCDE QNA: momentos de economía pequeña y abierta (bloque EPA de B1) ----
# Emergentes primero (bloque superior de las barras), avanzados después; el
# orden es FIJO para que los cuatro paneles se lean en paralelo.
_SOE_PAISES: dict[str, bool] = {   # code -> emergente
    "TUR": True, "CHL": True, "COL": True, "MEX": True,
    "AUS": False, "DEU": False, "CAN": False, "USA": False,
}


def qna_apertura(*, refresh: bool = False) -> pd.DataFrame:
    """Consumo de hogares, PIB, exportaciones e importaciones trimestrales.

    Volúmenes (PRICE_BASE L, o Q donde no hay encadenado: MEX) para las
    volatilidades de c y de y; precios corrientes (V) para el cociente
    nx/y, que como razón de volúmenes encadenados no es aditivo. Misma
    clave SDMX de 13 dimensiones que ``qna_ag_hogares``. Cachea
    ``data_curso/oecd_qna_apertura.csv``.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "oecd_qna_apertura.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    from puremacro.fetch._oecd_sdmx import get_sdmx_csv
    paises = sorted(_SOE_PAISES)
    partes = []
    for i in range(0, len(paises), 4):
        chunk = "+".join(paises[i:i + 4])
        for trans, sector, var in (("P3", "S1M", "conh"), ("B1GQ", "S1", "gdp"),
                                   ("P6", "S1", "exp"), ("P7", "S1", "imp")):
            key = ".".join(["Q", "Y", chunk, sector, "", trans,
                            "", "", "", "XDC", "", "", ""])
            raw = get_sdmx_csv(
                "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_NATIO_CURR,",
                key, "1994")
            if raw.empty:
                continue
            raw = raw.copy()
            raw["variable"] = var
            partes.append(raw)
    if not partes:
        raise RuntimeError("OCDE QNA no devolvió nada para la figura EPA")
    crudo = pd.concat(partes, ignore_index=True)

    filas = []
    for code in paises:
        for var in ("conh", "gdp", "exp", "imp"):
            sub = crudo[(crudo["REF_AREA"] == code)
                        & (crudo["variable"] == var)]
            bases = set(sub["PRICE_BASE"])
            for preferidos, etiqueta in ((("L", "Q"), "vol"), (("V",), "nom")):
                pb = next((b for b in preferidos if b in bases), None)
                if pb is None:
                    print(f"  [aviso] {code}/{var} sin base {etiqueta}")
                    continue
                s = (sub[sub["PRICE_BASE"] == pb]
                     .sort_values("TIME_PERIOD")
                     .drop_duplicates("TIME_PERIOD"))
                fechas = pd.PeriodIndex(s["TIME_PERIOD"].astype(str),
                                        freq="Q").to_timestamp(how="start")
                filas.append(pd.DataFrame({
                    "code": code, "date": fechas,
                    "variable": f"{var}_{etiqueta}",
                    "value": pd.to_numeric(s["OBS_VALUE"],
                                           errors="coerce").to_numpy(),
                    "price_base": pb}))
    df = pd.concat(filas, ignore_index=True).dropna(subset=["value"])
    df = df.sort_values(["code", "variable", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return df


def momentos_apertura(*, refresh: bool = False,
                      ini: str = "1995-01-01",
                      fin: str = "2019-10-01") -> pd.DataFrame:
    """Los cuatro momentos del ciclo abierto, filtro HP (lambda=1600).

    y y c en logaritmos (x100); nx/y en puntos porcentuales del PIB
    nominal. Devuelve una fila por país con sigma(y), sigma(c)/sigma(y),
    sigma(nx/y) y corr(nx/y, y), todos sobre el componente cíclico.
    """
    df = qna_apertura(refresh=refresh)
    filas = []
    for code, emergente in _SOE_PAISES.items():
        p = df[df["code"] == code].pivot_table(
            index="date", columns="variable", values="value")
        need = ["conh_vol", "gdp_vol", "exp_nom", "imp_nom", "gdp_nom"]
        if not set(need) <= set(p.columns):
            print(f"  [aviso] {code} sin todas las series — omitido")
            continue
        p = p.loc[ini:fin, need].dropna()
        if len(p) < 40:
            print(f"  [aviso] {code} con muestra corta ({len(p)}) — omitido")
            continue
        cy, _ = hp_filter(100.0 * np.log(p["gdp_vol"]), 1600.0)
        cc, _ = hp_filter(100.0 * np.log(p["conh_vol"]), 1600.0)
        cn, _ = hp_filter(
            100.0 * (p["exp_nom"] - p["imp_nom"]) / p["gdp_nom"], 1600.0)
        filas.append({
            "code": code, "emergente": emergente,
            "inicio": p.index[0].year, "n": len(p),
            "sigma_y": cy.std(), "ratio_cy": cc.std() / cy.std(),
            "sigma_nxy": cn.std(),
            "corr_nxy_y": float(np.corrcoef(cn, cy)[0, 1])})
    return pd.DataFrame(filas)


# ranura: ancha  usos: Slides07mav.tex (marco 34, «El ciclo mexicano no es el de Estados Unidos con más informalidad»), Slides01mav.tex (marco 3, columna 0.48)
def fig_soe_momentos(refresh: bool = False) -> None:
    """44. Momentos del ciclo abierto: emergentes vs avanzados (mazo B1).

    Cuatro paneles con el mismo orden de países: sigma(y), sigma(c)/sigma(y),
    sigma(nx/y) y corr(nx/y, y). Ventana 1995--2019 (COL arranca en 2005Q1 y
    CHL y TUR en 1996Q1; la lámina declara la muestra efectiva): se
    excluye la COVID a propósito, porque un choque común de tamaño
    inaudito comprime justo el contraste que la figura mide.

    DIBUJO: una fila de cuatro paneles a ranura «ancha» (una rejilla 2×2 no
    se lee a tamaño de ranura), con el eje de países compartido; los grupos
    se nombran a la izquierda de los códigos (sin leyenda) y cada panel lleva
    como título la magnitud que dibuja. Sin nota de fuente.
    """
    d = momentos_apertura(refresh=refresh)
    d = d.set_index("code").loc[[c for c in _SOE_PAISES if c in
                                 set(d["code"])]].reset_index()
    ypos = np.arange(len(d))[::-1]          # primer país arriba
    emergente = d["emergente"].to_numpy(dtype=bool)
    colores = [BARRA_COLORES[0] if e else BARRA_COLORES[2] for e in emergente]
    hatch = ["//" if e else "" for e in emergente]

    fig, axes = plt.subplots(1, 4, figsize=LAMINA["ancha"], sharey=True,
                             layout="constrained")
    paneles = [
        ("sigma_y", "σ(y), %", None, "{:.2f}"),
        ("ratio_cy", "σ(c) / σ(y)", 1.0, "{:.2f}"),
        ("sigma_nxy", "σ(nx/y), pp", None, "{:.2f}"),
        ("corr_nxy_y", "corr(nx/y, y)", 0.0, "{:+.2f}"),
    ]
    for ax, (col, titulo, vref, fmt) in zip(axes, paneles):
        barras = ax.barh(ypos, d[col], height=0.72, color=colores, linewidth=0,
                         zorder=2)
        for b, h in zip(barras, hatch):
            b.set_hatch(h)
        if vref is not None:
            ax.axvline(vref, color=SPINE, lw=0.8, ls=(0, (3, 2)), zorder=3)
        ax.set_yticks(ypos, d["code"])
        # Sin marcas en el eje y: con sharey solo el primer panel las rotula,
        # y en el panel de corr los guioncitos sueltos se confunden con los
        # signos menos de las cifras.
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(titulo)

        for k, v in enumerate(d[col]):
            dentro = v >= 0
            t = ax.annotate(menos(fmt.format(v)), xy=(v, ypos[k]),
                            xytext=(3 if dentro else -3, 0),
                            textcoords="offset points", color=TEXTO,
                            va="center", ha="left" if dentro else "right")
            # Halo de tarjeta: la rejilla (y en el panel de corr, la línea
            # de −1) pasa por detrás de la cifra en vez de partirla.
            t.set_path_effects(_halo(FONDO))
        lo, hi = ax.get_xlim()
        # Las cifras de las barras negativas van a la izquierda de la barra:
        # ese panel necesita holgura o el número toca el marco.
        izq = 0.42 if bool((d[col] < 0).any()) else 0.0
        ax.set_xlim(lo - izq * (hi - lo), hi + 0.28 * (hi - lo))
        ax.set_ylim(-0.7, len(d) - 0.3)

    # Los grupos, a la izquierda de los códigos: sin leyenda.
    for es_emergente, nombre in ((True, "emergentes"), (False, "avanzados")):
        filas = ypos[emergente == es_emergente]
        axes[0].annotate(nombre, xy=(-0.42, filas.mean()),
                         xycoords=("axes fraction", "data"), color=NOTA,
                         ha="center", va="center", rotation=90,
                         annotation_clip=False)
    guardar(fig, "fig_soe_momentos.pdf")



# --- B1: el hecho de AG como problema de MEDICIÓN --------------------------
# Dos figuras hermanas. La primera mide el MISMO hecho de México con diez
# fichas defendibles (serie × ventana × filtro × ámbito de estimación de la
# tendencia) y enseña que el cociente cruza 1.0 sin que se toque el dato
# crudo. La segunda pone a México en la sección cruzada de 21 países y añade
# el hallazgo incómodo: es el único de la muestra compilado en volúmenes de
# BASE FIJA. La banda de convención que dibuja la segunda usa SOLO las fichas
# de consumo de hogares, que es la serie con la que están medidas sus barras.
#
# Emergentes según la clasificación de Aguiar–Gopinath (2007), que cuenta a
# COREA entre los emergentes de su muestra. Es DELIBERADAMENTE distinta de
# _AG_PAISES (donde KOR es avanzado, criterio de membresía OCDE): esa figura
# discute otra cosa y no se toca. Con este corte la dicotomía AG se sostiene
# en σ(y) (1.79 contra 1.25 de media) pero NO como dicotomía limpia en el
# cociente: hay ratio>1 en 5 de 8 emergentes y en 4 de 13 avanzados.
_SOE_EMERGENTES = frozenset(
    {"MEX", "CHL", "COL", "TUR", "POL", "HUN", "CRI", "KOR"})

# Las DIEZ fichas de medición defendibles del mismo hecho, con el valor
# CONGELADO (verificado el 7-ago-2026) que cada una debe reproducir. La tabla
# no es decorativa: convenciones_mex() aborta si el dato del día deja de casar,
# que es justo el fallo silencioso que esta lámina denuncia.
#
# Cuatro campos de la ficha, y los cuatro mueven la cifra:
#   serie   'hogares' = P3 del sector S1M (hogares + ISFLSH), la del curso;
#           'total'   = P3 de la economía (S1, con consumo público), que es la
#           que trae oecd_qna_scb.csv. Cambiar de serie mueve el cociente
#           TANTO como cambiar de ventana (0.848 contra 0.959, mismo PIB).
#   ini/fin ventana pedida.
#   filtro  HP (λ=1600) o Hamilton(8,4).
#   ambito  sobre qué datos se ESTIMA la tendencia. 'ventana' = las dos series
#           se recortan a la ventana ANTES de filtrar. 'serie' = cada serie se
#           filtra sobre TODO su rango disponible (hasta 2026Q1) y la ventana
#           solo recorta el final: la tendencia de 2019 se extrae con datos
#           que en 2019 no existían. Eso es LOOK-AHEAD, no «burn-in».
#
# 'muestra' y 'n' son la muestra EFECTIVA sobre la que se calcula σ. No se
# rotulan a mano: convenciones_mex() las DERIVA del índice del ciclo y aborta
# si no casan con lo congelado aquí, de modo que la figura no pueda volver a
# rotular «1995Q1–2019Q4» una fila calculada desde 1994Q1 (el defecto de la
# versión anterior). HP no pierde ninguna observación; Hamilton(8,4) pierde
# las h+p−1 = 11 primeras, y por eso sus muestras arrancan 11 trimestres
# después del inicio de la ventana pedida.
_MEX_CONVENCIONES: tuple[dict, ...] = (
    dict(serie="hogares", ini="1995-01-01", fin="2019-10-01", filtro="HP",
         ambito="ventana", canonica=True,
         muestra="1995Q1–2019Q4", n=100, ratio=0.959),
    dict(serie="hogares", ini="1995-01-01", fin="2019-10-01",
         filtro="Hamilton", ambito="ventana", canonica=True,
         muestra="1997Q4–2019Q4", n=89, ratio=0.968),
    dict(serie="hogares", ini="1995-01-01", fin="2019-10-01", filtro="HP",
         ambito="serie", canonica=False,
         muestra="1994Q1–2019Q4", n=104, ratio=1.007),
    dict(serie="hogares", ini="1995-01-01", fin="2019-10-01",
         filtro="Hamilton", ambito="serie", canonica=False,
         muestra="1996Q4–2019Q4", n=93, ratio=1.032),
    dict(serie="hogares", ini="1994-01-01", fin="2019-10-01", filtro="HP",
         ambito="ventana", canonica=False,
         muestra="1994Q1–2019Q4", n=104, ratio=0.998),
    dict(serie="hogares", ini="1994-01-01", fin="2019-10-01",
         filtro="Hamilton", ambito="ventana", canonica=False,
         muestra="1996Q4–2019Q4", n=93, ratio=1.004),
    dict(serie="hogares", ini="1995-01-01", fin="2026-01-01", filtro="HP",
         ambito="ventana", canonica=False,
         muestra="1995Q1–2026Q1", n=125, ratio=1.050),
    dict(serie="hogares", ini="1995-01-01", fin="2026-01-01",
         filtro="Hamilton", ambito="ventana", canonica=False,
         muestra="1997Q4–2026Q1", n=114, ratio=1.088),
    dict(serie="hogares", ini="1995-01-01", fin="2026-01-01",
         filtro="Hamilton", ambito="serie", canonica=False,
         muestra="1996Q4–2026Q1", n=118, ratio=1.113),
    # La décima cierra el argumento: misma ventana, mismo filtro, mismo PIB y
    # misma alineación que la canónica — solo cambia la DEFINICIÓN de c, y el
    # cociente cae a 0.848. Con ninguna de las dos series el México canónico
    # supera 1.
    dict(serie="total", ini="1995-01-01", fin="2019-10-01", filtro="HP",
         ambito="ventana", canonica=False,
         muestra="1995Q1–2019Q4", n=100, ratio=0.848),
)
# Rango COMPLETO del cache de hogares (lo que ve una fila «toda la serie»).
# La nota al pie lo declara y convenciones_mex() aborta si deja de ser cierto.
_MEX_RANGO_CACHE = "1994Q1–2026Q1"


def _ciclo(s: pd.Series, filtro: str) -> pd.Series:
    """Componente cíclico de una serie en 100·log: 'HP' (λ=1600) o Hamilton(8,4).

    Devuelve siempre una Series indexada y SIN los NaN del arranque, para
    que σ se calcule con ddof=1 sobre las observaciones que existen.
    """
    c = (hp_filter(s, 1600.0)[0] if filtro == "HP"
         else hamilton_filter(s, 8, 4)[0])
    return pd.Series(np.asarray(c, dtype=float), index=s.index).dropna()


def _rango_q(idx) -> str:
    """'1996Q4–2019Q4' a partir del índice trimestral de una serie."""
    a, b = pd.Timestamp(idx[0]), pd.Timestamp(idx[-1])
    return (f"{a.year}Q{(a.month - 1) // 3 + 1}–"
            f"{b.year}Q{(b.month - 1) // 3 + 1}")


def convenciones_mex(*, refresh: bool = False) -> pd.DataFrame:
    """σ(c)/σ(y) de México bajo las diez fichas de _MEX_CONVENCIONES.

    ambito='ventana': las dos series se recortan a la MISMA ventana ANTES de
    filtrar, así que la tendencia se estima solo con datos de la ventana.
    ambito='serie': el descuido habitual — cada serie se filtra sobre TODO su
    rango disponible (hasta 2026Q1) y la ventana solo se aplica al final, al
    calcular σ sobre el ciclo. Eso es LOOK-AHEAD: la tendencia de 2019 se
    extrae con información posterior a 2019, que en su momento no existía. No
    es «burn-in»: HP devuelve ciclo para TODAS las observaciones y no pierde
    ninguna; Hamilton(8,4) sí pierde las h+p−1 = 11 primeras, y por eso su
    muestra efectiva arranca 11 trimestres después del inicio de la ventana.

    Devuelve una fila por ficha con la muestra EFECTIVA de σ ('muestra', 'n')
    DERIVADA del índice del ciclo — nunca el rótulo pedido —, y aborta si
    muestra, n o cociente se apartan de los valores congelados.
    """
    hog = qna_ag_hogares(refresh=refresh)
    hog = hog[hog["code"] == "MEX"]
    piv_h = 100.0 * hog.pivot_table(index="date", columns="variable",
                                    values="value")
    tot = qna_scb(refresh=refresh)
    tot = tot[tot["code"] == "MEX"]
    piv_t = 100.0 * tot.pivot_table(index="date", columns="variable",
                                    values="value")
    rango = _rango_q(piv_h[["log_conh_real", "log_gdp_real"]].dropna().index)
    if rango != _MEX_RANGO_CACHE:
        raise RuntimeError(
            "la nota al pie de la figura declara que el cache de hogares "
            f"cubre {_MEX_RANGO_CACHE} y ahora cubre {rango} — actualizar "
            "_MEX_RANGO_CACHE y los valores congelados de _MEX_CONVENCIONES")

    filas = []
    for f in _MEX_CONVENCIONES:
        piv, ccol = ((piv_h, "log_conh_real") if f["serie"] == "hogares"
                     else (piv_t, "log_con_real"))
        if f["ambito"] == "ventana":
            p = piv[[ccol, "log_gdp_real"]].loc[f["ini"]:f["fin"]].dropna()
            cc = _ciclo(p[ccol], f["filtro"])
            cy = _ciclo(p["log_gdp_real"], f["filtro"])
        else:
            cc = _ciclo(piv[ccol].dropna(), f["filtro"]).loc[:f["fin"]]
            cy = _ciclo(piv["log_gdp_real"].dropna(),
                        f["filtro"]).loc[:f["fin"]]
        if not cc.index.equals(cy.index):
            raise RuntimeError(
                f"{f['serie']}/{f['filtro']}/{f['ambito']}: c e y quedan con "
                "muestras distintas, la fila no tiene una «muestra de σ» "
                "única que rotular")
        sc, sy = cc.std(ddof=1), cy.std(ddof=1)
        filas.append({"serie": f["serie"], "filtro": f["filtro"],
                      "ambito": f["ambito"], "canonica": f["canonica"],
                      "muestra": _rango_q(cy.index), "n": len(cy),
                      "sigma_y": sy, "sigma_c": sc, "ratio": sc / sy,
                      "muestra_congelada": f["muestra"],
                      "n_congelado": f["n"], "congelado": f["ratio"],
                      "rango_cache": rango})
    d = pd.DataFrame(filas)
    malas = d[((d["ratio"] - d["congelado"]).abs() > 0.001)
              | (d["n"] != d["n_congelado"])
              | (d["muestra"] != d["muestra_congelada"])]
    if len(malas):
        detalle = "; ".join(
            f"{r.serie}/{r.filtro}/{r.ambito}: {r.muestra} n={r.n} "
            f"ratio={r.ratio:.3f} (congelado {r.muestra_congelada} "
            f"n={r.n_congelado} ratio={r.congelado:.3f})"
            for r in malas.itertuples())
        raise RuntimeError(
            "las convenciones de MEX ya no reproducen la tabla congelada "
            f"del 7-ago-2026 — {detalle}")
    return d


def momentos_ag_seccion(*, refresh: bool = False, ini: str = "1995-01-01",
                        fin: str = "2019-10-01") -> pd.DataFrame:
    """σ(y) y σ(c)/σ(y) (HP y Hamilton) país a país, muestra ALINEADA.

    Una fila por país con la BASE DE PRECIOS con la que la OCDE compila sus
    volúmenes (L encadenado, Q base fija): sin ella la sección cruzada no es
    comparable y la figura lo declara.
    """
    df = qna_ag_hogares(refresh=refresh)
    filas = []
    for code in sorted(df["code"].unique()):
        sub = df[df["code"] == code]
        piv = 100.0 * sub.pivot_table(index="date", columns="variable",
                                      values="value")
        if not {"log_conh_real", "log_gdp_real"} <= set(piv.columns):
            print(f"  [aviso] {code} sin C de hogares o PIB — omitido")
            continue
        p = piv.loc[ini:fin].dropna()
        if len(p) < 40:
            print(f"  [aviso] {code} con muestra corta ({len(p)}) — omitido")
            continue
        cy, cc = _ciclo(p["log_gdp_real"], "HP"), _ciclo(p["log_conh_real"], "HP")
        hy = _ciclo(p["log_gdp_real"], "Hamilton")
        hc = _ciclo(p["log_conh_real"], "Hamilton")
        filas.append({
            "code": code, "emergente": code in _SOE_EMERGENTES,
            "price_base": sub["price_base"].iloc[0], "n": len(p),
            "sigma_y": cy.std(ddof=1),
            "ratio_hp": cc.std(ddof=1) / cy.std(ddof=1),
            "ratio_ham": hc.std(ddof=1) / hy.std(ddof=1),
            "corr_cy": float(np.corrcoef(cc, cy)[0, 1])})
    return pd.DataFrame(filas)


# ranura: ancha  usos: Slides07mav.tex (marco 35, «La misma pregunta, diez convenciones…»), Slides01mav.tex (marco 11, columna 0.5)
def fig_mex_sigma_convenciones(refresh: bool = False) -> None:
    """46. σ(c)/σ(y) de México bajo diez fichas de medición (mazo B1).

    Cambian cuatro decisiones que casi nadie declara: la serie de consumo
    (hogares S1M o total S1), la ventana (1994/1995 de inicio, con o sin
    COVID), el filtro (HP λ=1600 o Hamilton 8,4) y si la tendencia se estima
    solo con datos de la ventana o con toda la serie (look-ahead). El
    cociente va de 0.85 a 1.11 y cruza el 1.0 por el camino, o sea que "¿el
    consumo mexicano es más volátil que el producto?" no tiene respuesta sin
    fijar convención.

    DIBUJO: ranura «ancha»; la mitad izquierda es la FICHA de medición
    (serie / muestra de σ / n / filtro / ámbito), en pulgadas desde el borde
    de la figura, y la derecha el eje del cociente. El relleno del marcador
    (lleno = suaviza, hueco = amplifica) se explica con dos rótulos en la
    fila de cabecera, sin leyenda. Sin título ni nota de fuente: la ficha
    larga (look-ahead, base fija, ddof) va en la lámina.
    """
    from matplotlib.transforms import blended_transform_factory

    d = (convenciones_mex(refresh=refresh)
         .sort_values("ratio").reset_index(drop=True))
    ypos = np.arange(len(d))
    canon = np.flatnonzero(d["canonica"].to_numpy())
    otra = np.flatnonzero((d["serie"] != "hogares").to_numpy())
    # Las bandas se dibujan como UN bloque contiguo: si el orden por cociente
    # dejara de agrupar esas filas, la banda mentiría sobre qué señala.
    for bloque, nombre in ((canon, "canónicas"), (otra, "de otra serie")):
        if bloque.size == 0 or bloque.max() - bloque.min() + 1 != bloque.size:
            raise RuntimeError(
                f"las filas {nombre} dejaron de ser contiguas al ordenar por "
                "cociente — la banda de la figura señalaría filas ajenas")

    # Sin layout automático: la ficha se coloca en pulgadas y movería el eje.
    fig, ax = plt.subplots(figsize=LAMINA["ancha"])
    fig.subplots_adjust(left=0.64, right=0.985, top=0.96, bottom=0.15)
    y_cab = len(d) - 0.30                   # fila de cabecera

    ax.axhspan(canon.min() - 0.5, canon.max() + 0.5, color=RECESION, zorder=0)
    # La fila de OTRA serie se marca con recuadro punteado (no con otra banda
    # gris: la banda gris ya significa "convención canónica"); su celda de la
    # ficha dice «total ‡» y la lámina explica el ‡ (consumo final total, S1).
    ax.axhspan(otra.min() - 0.44, otra.max() + 0.44, facecolor="none",
               edgecolor=NOTA, lw=0.8, ls=(0, (3, 3)), zorder=1)
    # vlines y no axvline: la referencia cubre las filas, no la cabecera.
    ax.vlines(1.0, -0.55, len(d) - 0.45, color=TINTA, lw=1.6, zorder=2)
    for k, v in enumerate(d["ratio"]):
        # Relleno = el consumo suaviza (σc<σy); hueco = el consumo amplifica.
        # El mensaje va en el RELLENO del marcador, no en el color.
        if v < 1.0:
            ax.plot(v, k, marker="o", ms=5.5, color=TINTA, ls="none", zorder=4)
        else:
            ax.plot(v, k, marker="s", ms=5.0, mfc=FONDO, mec=TINTA, mew=1.2,
                    ls="none", zorder=4)
        # La cifra se aleja de la línea 1.0 (izquierda si suaviza, derecha si
        # amplifica): así ninguna etiqueta se monta sobre la referencia.
        lado = 1 if v > 1.0 else -1
        ax.annotate(f"{v:.2f}", xy=(v, k), xytext=(6 * lado, 0),
                    textcoords="offset points", color=TINTA, va="center",
                    ha="left" if lado > 0 else "right", zorder=5)

    # Ficha de medición a la izquierda del eje (x en pulgadas desde el borde
    # izquierdo de la figura, y en datos): una columna por campo que cambia.
    # «Muestra de σ» y «n» son la muestra EFECTIVA, no la ventana pedida.
    tr = blended_transform_factory(fig.dpi_scale_trans, ax.transData)
    # Anchos medidos a 8,5 pt: Consumo 0.56, Muestra 0.98, n 0.22, Filtro
    # 0.55, Filtro sobre 0.75; huecos de 0.08 in; el eje arranca en 3.52 in.
    columnas = (
        (0.02, "left", "Consumo",
         ["hogares" if s == "hogares" else "total ‡" for s in d["serie"]]),
        (0.66, "left", "Muestra de σ", list(d["muestra"])),
        (1.94, "right", "n", [str(v) for v in d["n"]]),
        (2.02, "left", "Filtro", list(d["filtro"])),
        (2.65, "left", "Filtro sobre",
         ["la ventana" if a == "ventana" else "toda la serie"
          for a in d["ambito"]]))
    for xin, ha, cabecera, valores in columnas:
        ax.text(xin, y_cab, cabecera, transform=tr, color=NOTA, ha=ha,
                va="bottom", clip_on=False)
        for k, v in enumerate(valores):
            ax.text(xin, k, v, transform=tr, color=TINTA, ha=ha, va="center",
                    clip_on=False)

    # Clave del relleno, en la cabecera del eje: a cada lado de la línea 1.0.
    ax.annotate("●  suaviza", xy=(1.0, y_cab), xytext=(-4, 0),
                textcoords="offset points", color=TEXTO, ha="right",
                va="bottom")
    ax.annotate("□  amplifica", xy=(1.0, y_cab), xytext=(4, 0),
                textcoords="offset points", color=TEXTO, ha="left",
                va="bottom")
    ax.annotate("canónicas\ndel curso", xy=(1.0, canon.mean()),
                xycoords=("axes fraction", "data"), xytext=(-4, 0),
                textcoords="offset points", color=NOTA, ha="right",
                va="center", linespacing=1.05)

    ax.set_yticks(ypos, [""] * len(d))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(d) + 0.55)
    ax.set_xlim(0.76, 1.19)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.1))
    ax.set_xlabel("σ(c) / σ(y), ciclo")
    guardar(fig, "fig_mex_sigma_convenciones.pdf")



# ranura: media_alta  usos: Slides07mav.tex (marco 37, «México está en la mediana de 21 países, y es el único medido en base fija»)
def fig_soe_ratio_seccion_cruzada(refresh: bool = False) -> None:
    """47. σ(c)/σ(y) del ciclo HP en 21 países, 1995–2019 (mazo B1).

    México cae en la mediana de la muestra, no en la cola: la dicotomía
    emergente/avanzado aguanta en σ(y) y en promedios de grupo, pero no como
    corte limpio en el cociente. Y hay un problema de medición antes que de
    modelo: México es el ÚNICO de los 21 compilado en volúmenes de base fija.

    DIBUJO: ranura «media_alta» (21 filas no caben en «media»); los códigos
    de país van a 6,5 pt por densidad. Los grupos se nombran junto a la
    barra más alta de cada uno (sin leyenda); la banda de convención de
    México lleva su rótulo al lado y la mediana va en una nota corta. Sin
    título ni nota de fuente: la ficha (base fija, Hamilton, muestra) va en
    la lámina.
    """
    from matplotlib import patheffects

    d = (momentos_ag_seccion(refresh=refresh)
         .sort_values("ratio_hp").reset_index(drop=True))
    # Solo las fichas de CONSUMO DE HOGARES: las 21 barras de esta figura se
    # miden con esa serie, y meter en la banda la ficha de consumo total (‡ de
    # fig_mex_sigma_convenciones, 0.85) compararía peras con manzanas — justo
    # el error que ambas láminas denuncian. La banda sigue siendo 0.96–1.11.
    conv = convenciones_mex(refresh=refresh)
    conv = conv[conv["serie"] == "hogares"]
    lo, hi = float(conv["ratio"].min()), float(conv["ratio"].max())
    k_mex = int(d.index[d["code"] == "MEX"][0])
    r_mex = float(d.loc[k_mex, "ratio_hp"])
    med = float(d["ratio_hp"].median())
    pct = 100.0 * float((d["ratio_hp"] < r_mex).mean())
    # El argumento de la lámina, contado por el propio dato: la banda de
    # convención de México es más ancha que lo que lo separa de sus vecinos.
    cerca = int(((d["ratio_hp"] - r_mex).abs() <= (hi - lo)).sum() - 1)
    fijas = d.loc[d["price_base"] == "Q", "code"].tolist()
    if fijas != ["MEX"]:
        raise RuntimeError(
            "la figura afirma que MEX es el único en base fija; el cache "
            f"dice {fijas or 'ninguno'} — revisar oecd_qna_ag_hogares.csv")

    ypos = np.arange(len(d))
    emergente = d["emergente"].to_numpy(dtype=bool)
    # Emergentes: gris medio + tramado; avanzados: gris claro liso. México,
    # protagonista, en tinta (y sigue llevando el tramado de emergente).
    colores = [TINTA if c == "MEX" else BARRA_COLORES[1] if e
               else BARRA_COLORES[3] for c, e in zip(d["code"], emergente)]
    hatch = ["//" if e else "" for e in emergente]

    fig, ax = plt.subplots(figsize=LAMINA["media_alta"], layout="constrained")
    ax.axvspan(lo, hi, color=RECESION, zorder=0)
    barras = ax.barh(ypos, d["ratio_hp"], height=0.72, color=colores,
                     linewidth=0, zorder=2)
    for b, h in zip(barras, hatch):
        b.set_hatch(h)
    ax.axvline(1.0, color=TINTA, lw=0.8, ls=(0, (3, 2)), zorder=3)

    # Banda de convención sobre la propia fila de México (barra en I).
    ax.hlines(k_mex, lo, hi, color=TINTA, lw=1.4, zorder=6)
    ax.vlines([lo, hi], k_mex - 0.32, k_mex + 0.32, color=TINTA, lw=1.4,
              zorder=6)
    ax.annotate(f"{lo:.2f}–{hi:.2f} según\nla convención", xy=(hi, k_mex),
                xytext=(4, 0), textcoords="offset points", color=TINTA,
                va="center", linespacing=1.05, zorder=6)
    t = ax.annotate(f"{r_mex:.2f}", xy=(r_mex, k_mex), xytext=(-3, 0),
                    textcoords="offset points", color=FONDO, va="center",
                    ha="right", zorder=6)
    t.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground=TINTA)])

    # Los grupos, junto a una barra alta de cada uno (sin leyenda). Si las
    # dos elegidas caen en filas contiguas —lo normal, porque la figura va
    # ordenada por cociente— la segunda baja a la siguiente candidata
    # separada al menos cuatro filas: pegados se leen como un solo bloque
    # de dos renglones y no como dos etiquetas de grupo.
    elegidas: dict[str, int] = {}
    for es_emergente, nombre in ((True, "emergentes"), (False, "avanzados")):
        cand = sorted([int(k) for k in ypos if emergente[k] == es_emergente
                       and d.loc[k, "code"] != "MEX"],
                      key=lambda j: d.loc[j, "ratio_hp"], reverse=True)
        lejos = [k for k in cand
                 if all(abs(k - v) >= 4 for v in elegidas.values())]
        k = (lejos or cand)[0]
        elegidas[nombre] = k
        ax.annotate(nombre, xy=(d.loc[k, "ratio_hp"], k), xytext=(4, 0),
                    textcoords="offset points", color=TEXTO, va="center")


    etiquetas = [c + (" †" if c == "MEX" else "") for c in d["code"]]
    ax.set_yticks(ypos, etiquetas, fontsize=6.5)
    for tk, code in zip(ax.get_yticklabels(), d["code"]):
        if code == "MEX":
            tk.set_fontweight("bold")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.8, len(d) - 0.2)
    ax.set_xlim(0.0, float(d["ratio_hp"].max()) + 0.62)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax.set_xlabel("σ(c) / σ(y), ciclo HP")

    nota = ax.annotate(f"mediana: {med:.2f}\nMéxico: percentil {pct:.0f}\n"
                       f"su banda cubre\na {cerca} países",
                       xy=(0.98, 0.02), xycoords="axes fraction", color=NOTA,
                       ha="right", va="bottom", linespacing=1.05, zorder=6)
    # Halo de tarjeta: la línea 1.0 y la banda pasan por detrás de la nota.
    nota.set_path_effects([patheffects.withStroke(linewidth=2.5,
                                                  foreground=FONDO)])
    guardar(fig, "fig_soe_ratio_seccion_cruzada.pdf")



# --- B1: las otras dos cosas que tampoco son «el dato» ----------------------
# Las dos láminas anteriores mueven la CONVENCIÓN (serie × ventana × filtro ×
# ámbito) y la MUESTRA de países. Faltan dos decisiones que ni siquiera se
# suelen escribir en la ficha de medición:
#   (a) la EDICIÓN con la que se corre el cálculo — fig_mex_sigma_vintages;
#   (b) la BASE DE PRECIOS con la que el país compila sus volúmenes —
#       fig_base_fija_vs_encadenado.
# La primera es un hecho medido y contundente. La segunda es una hipótesis
# bien planteada que los datos NO resuelven, y la lámina tiene que decirlo así.

# Snapshot del dataflow de REVISIONES de la OCDE (331 ediciones mensuales,
# 1999-02 a 2026-08, de las dos series de México). Congelado a propósito y
# --refresh NO lo toca: un experimento SOBRE vintages que cambiara con el
# vintage del día no sería reproducible ni calificable. Para refrescarlo hay
# que rehacer a mano la consulta declarada en _FICHAS y volver a congelar.
_STES_MEX = "oecd_stes_revisiones_mex.csv"
_STES_Y, _STES_C = "B1GQ_Q", "P3_S1M_Q"   # PIB y consumo de hogares, volúmenes

# La ventana del experimento es FIJA y es la canónica del curso: lo ÚNICO que
# cambia entre las 75 corridas es la edición de los datos.
_VINT_INI, _VINT_FIN, _VINT_N = "1995-01-01", "2019-10-01", 100

# Verificado el 7-ago-2026. Si el archivo cambia, la figura aborta: es la misma
# disciplina de convenciones_mex(), aplicada al eje que esta lámina mide.
_VINT_CONGELADO = dict(
    n_ediciones=75, ed_ini=202004, ed_fin=202608,
    ratio_min=0.959, ratio_max=1.051, rango=0.093, mediana=0.965,
    ratio_ultima=0.959, cruces=3, salto_max=0.092, ed_salto=202401,
    sigma_y_min=1.739, sigma_y_max=1.913,
    sigma_c_min=1.683, sigma_c_max=1.836,
    # edición -> (sigma_y, sigma_c, ratio): el episodio, trimestre a trimestre.
    episodio={202309: (1.744, 1.684, 0.965), 202310: (1.744, 1.834, 1.051),
              202311: (1.744, 1.834, 1.051), 202312: (1.744, 1.834, 1.051),
              202401: (1.911, 1.834, 0.959)},
)
# Las dos ediciones de 2026 que publican SOLO el consumo (sin PIB) y por eso
# no entran: declararlas es parte de la ficha, no un detalle.
_VINT_SIN_PIB = (202603, 202604)


def sigma_vintages_mex(*, refresh: bool = False) -> pd.DataFrame:
    """σ(c), σ(y) y su cociente en la ventana FIJA 1995Q1–2019Q4, edición a edición.

    Un renglón por EDICIÓN de los datos. La ventana, el filtro (HP λ=1600), el
    país y el orden de las operaciones (recortar las dos series ANTES de
    filtrar) son idénticos en las 75 corridas: n = 100 siempre. Lo único que
    cambia es qué edición del dato se usa.

    ``refresh`` se acepta por uniformidad del registro de figuras pero se
    ignora: el archivo es un snapshot congelado (véase el comentario de
    _STES_MEX).
    """
    ruta = ruta_dato(_STES_MEX)
    if not ruta.exists():
        raise RuntimeError(
            f"falta {ruta.name}: es un snapshot congelado del dataflow de "
            "revisiones de la OCDE y no tiene ruta de descarga en vivo")
    d = pd.read_csv(ruta)
    d["date"] = pd.PeriodIndex(
        d["periodo"].astype(str).str.replace("-Q", "Q", regex=False),
        freq="Q").to_timestamp(how="start")

    filas, sin_pib = [], []
    for ed, g in d.groupby("edicion", sort=True):
        piv = g.pivot_table(index="date", columns="serie", values="valor")
        if not {_STES_Y, _STES_C} <= set(piv.columns):
            if int(ed) >= _VINT_CONGELADO["ed_ini"]:
                sin_pib.append(int(ed))
            continue
        p = piv.loc[_VINT_INI:_VINT_FIN, [_STES_Y, _STES_C]].dropna()
        if len(p) != _VINT_N:      # ediciones viejas: la ventana no cabe entera
            continue
        cy = _ciclo(100.0 * np.log(p[_STES_Y]), "HP")
        cc = _ciclo(100.0 * np.log(p[_STES_C]), "HP")
        sy, sc = float(cy.std(ddof=1)), float(cc.std(ddof=1))
        filas.append({"edicion": int(ed),
                      "fecha_ed": pd.Timestamp(year=int(ed) // 100,
                                               month=int(ed) % 100, day=1),
                      "n": len(p), "sigma_y": sy, "sigma_c": sc,
                      "ratio": sc / sy})
    r = pd.DataFrame(filas).sort_values("edicion").reset_index(drop=True)

    f = _VINT_CONGELADO
    obs = {"n_ediciones": len(r), "ed_ini": int(r["edicion"].iloc[0]),
           "ed_fin": int(r["edicion"].iloc[-1]),
           "ratio_min": r["ratio"].min(), "ratio_max": r["ratio"].max(),
           "rango": r["ratio"].max() - r["ratio"].min(),
           "mediana": r["ratio"].median(),
           "ratio_ultima": r["ratio"].iloc[-1],
           "cruces": int((r["ratio"] > 1.0).sum()),
           "salto_max": r["ratio"].diff().abs().max(),
           "ed_salto": int(r.loc[r["ratio"].diff().abs().idxmax(), "edicion"]),
           "sigma_y_min": r["sigma_y"].min(), "sigma_y_max": r["sigma_y"].max(),
           "sigma_c_min": r["sigma_c"].min(), "sigma_c_max": r["sigma_c"].max()}
    malas = [f"{k}: {obs[k]} (congelado {f[k]})" for k in obs
             if (abs(obs[k] - f[k]) > 0.001 if isinstance(f[k], float)
                 else obs[k] != f[k])]
    if set(sin_pib) != set(_VINT_SIN_PIB):
        malas.append(f"ediciones sin PIB: {sin_pib} (congelado "
                     f"{list(_VINT_SIN_PIB)})")
    idx = r.set_index("edicion")
    for ed, (sy, sc, ra) in f["episodio"].items():
        if ed not in idx.index:
            malas.append(f"falta la edición {ed} del episodio")
            continue
        fila = idx.loc[ed]
        if (abs(fila["sigma_y"] - sy) > 0.001 or abs(fila["sigma_c"] - sc) > 0.001
                or abs(fila["ratio"] - ra) > 0.001):
            malas.append(f"ed. {ed}: σ(y)={fila['sigma_y']:.3f} "
                         f"σ(c)={fila['sigma_c']:.3f} r={fila['ratio']:.3f} "
                         f"(congelado {sy:.3f}/{sc:.3f}/{ra:.3f})")
    if malas:
        raise RuntimeError(
            "el experimento de vintages ya no reproduce lo congelado el "
            "7-ago-2026 — " + "; ".join(malas))
    return r


# ranura: media  usos: Slides07mav.tex (marco 36, «La misma ventana, el mismo filtro, el mismo país: cambia sólo la edición del dato»)
def fig_mex_sigma_vintages(refresh: bool = False) -> None:
    """48. σ(c)/σ(y) de México con ventana fija, edición a edición (mazo B1).

    Misma ventana (1995Q1–2019Q4, n=100), mismo filtro (HP λ=1600), mismo
    país, mismo orden de operaciones. Lo único que cambia es la EDICIÓN de los
    datos, y el cociente se mueve 0.093 y cruza el 1.0 en tres ediciones. El
    episodio es una revisión ESCALONADA: en oct-2023 la OCDE revisa el consumo
    (σ(c) 1.68 → 1.83) y el cociente salta a 1.05; la revisión del PIB no
    llega hasta ene-2024 (σ(y) 1.74 → 1.91) y lo devuelve a 0.96. Quien
    hubiera corrido este cálculo en noviembre de 2023 habría publicado lo
    contrario que quien lo corrió en enero de 2024.

    DIBUJO: dos paneles apilados a ranura «media» (el cociente arriba, las dos
    σ abajo), sin título ni nota de fuente —el mensaje, las cifras del
    episodio y la fuente van en la lámina—; las series se nombran junto a su
    salto y no en una leyenda.
    """
    import matplotlib.dates as mdates

    r = sigma_vintages_mex(refresh=refresh)
    # Amarre con la lámina hermana: la edición vigente TIENE que reproducir la
    # cifra canónica del curso, calculada desde otro cache y otra consulta.
    conv = convenciones_mex(refresh=refresh)
    canon = conv[conv["canonica"] & (conv["filtro"] == "HP")].iloc[0]
    ult = r.iloc[-1]
    if abs(float(canon["ratio"]) - float(ult["ratio"])) > 0.001:
        raise RuntimeError(
            "la última edición del archivo de revisiones "
            f"({ult['ratio']:.3f}) ya no reproduce la cifra canónica del "
            f"curso ({canon['ratio']:.3f}) — una de las dos láminas miente")

    x = r["fecha_ed"]
    ini_ep = pd.Timestamp("2023-10-01")     # revisan el CONSUMO
    fin_ep = pd.Timestamp("2024-01-01")     # llega la revisión del PIB
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=LAMINA["media"], sharex=True, layout="constrained",
        gridspec_kw=dict(height_ratios=[1.7, 1.0]))

    # El tramo por encima de 1.0 se sombrea en los DOS paneles: arriba se ve
    # el veredicto invertido, abajo se ve de dónde salió.
    for a in (ax, ax2):
        a.axvspan(ini_ep, fin_ep, color=RECESION, zorder=0)

    # --- panel superior: el cociente ---------------------------------------
    ax.axhline(1.0, color=TINTA, lw=0.9, ls="--", zorder=3)
    ax.annotate("σ(c) = σ(y)", xy=(1.0, 1.0), xycoords=("axes fraction",
                "data"), xytext=(-2, 2), textcoords="offset points",
                color=NOTA, ha="right", va="bottom")
    canonico = float(canon["ratio"])
    ax.axhline(canonico, color=NOTA, lw=0.7, ls=(0, (1.5, 2.5)), zorder=2)
    ax.plot(x, r["ratio"], marker="o", ms=1.8, mfc=TINTA, zorder=4,
            **{**S1, "linewidth": 1.2})
    # La edición vigente, marcada: es el número que llevan las otras dos
    # láminas del bloque de medición.
    ax.plot([x.iloc[-1]], [ult["ratio"]], marker="o", ms=5.5, mfc=FONDO,
            mec=TINTA, mew=1.0, ls="none", zorder=5)
    ax.annotate(f"vigente: {ult['ratio']:.3f}",
                xy=(x.iloc[-1], ult["ratio"]), xytext=(-2, -5),
                textcoords="offset points", color=NOTA, ha="right",
                va="top", zorder=6)
    # El salto del consumo se rotula ENCIMA del pico: a la izquierda no cabe
    # (el texto saldría del eje) y a la derecha está la vuelta a 0.959.
    ax.annotate("revisan el consumo\n(ed. oct-2023)",
                xy=(ini_ep, 1.0514), xytext=(-6, 9),
                textcoords="offset points", color=NOTA, ha="center",
                va="bottom", arrowprops=FLECHA, zorder=6)
    ax.set_ylim(0.920, 1.135)
    ax.set_yticks([0.95, 1.00, 1.05, 1.10])
    ax.set_ylabel("σ(c) / σ(y)")

    # --- panel inferior: de dónde viene el salto ---------------------------
    ax2.plot(x, r["sigma_y"], zorder=3, **{**S1, "linewidth": 1.2})
    ax2.plot(x, r["sigma_c"], zorder=3, **{**S2, "linewidth": 1.2})
    # Cada serie se nombra pegada a su salto, a la derecha del episodio: por
    # encima de σ(y) y por debajo de σ(c), donde no hay nada más.
    ax2.annotate("σ(c) +0.15", xy=(fin_ep, 1.834), xytext=(4, -3),
                 textcoords="offset points", color=NOTA, ha="left",
                 va="top", zorder=5)
    ax2.annotate("σ(y) +0.17", xy=(fin_ep, 1.911), xytext=(4, 2),
                 textcoords="offset points", color=NOTA, ha="left",
                 va="bottom", zorder=5)
    ax2.set_ylim(1.62, 2.03)
    ax2.set_yticks([1.7, 1.8, 1.9, 2.0])
    ax2.set_ylabel("σ (%)")
    ax2.set_xlabel("Edición del dato")
    ax2.set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2027-03-01"))
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar(fig, "fig_mex_sigma_vintages.pdf")



# --- La base de precios: hipótesis bien planteada que los datos no resuelven -
# Los CINCO países que la OCDE compila en base FIJA (PRICE_BASE=Q) son todos
# emergentes, y NINGUNO publica además la versión encadenada: la comparación
# intra-país L-vs-Q es imposible con esta fuente. El grupo de comparación
# encadenado se DECLARA aquí y no se elige después de ver el resultado: los
# siete emergentes de Aguiar–Gopinath (2007) que la OCDE compila en encadenado
# (_SOE_EMERGENTES menos México) más los tres avanzados de referencia del
# curso (USA, DEU, AUS). Es un grupo emparejado por nivel de desarrollo, no
# el panel entero: con los 20 encadenados del panel la diferencia sería MAYOR
# (+0.254), así que este corte es el test más exigente, no el más favorable.
_BASE_FIJA_ARCHIVO = "oecd_qna_base_fija_Q.csv"
_BASE_FIJA_INI, _BASE_FIJA_FIN = "2004-01-01", "2019-10-01"
_BASE_FIJA_Q = ("ARG", "IDN", "IND", "MEX", "ZAF")
_BASE_L_COMPARACION = ("CHL", "COL", "CRI", "HUN", "KOR", "POL", "TUR",
                       "AUS", "DEU", "USA")
# code -> (n efectivo, cociente congelado 7-ago-2026)
_BASE_CONGELADO = {
    "ARG": (64, 1.248), "IDN": (64, 1.062), "IND": (63, 0.836),
    "MEX": (64, 1.065), "ZAF": (64, 1.646),
    "AUS": (64, 1.619), "CHL": (64, 1.308), "COL": (60, 0.833),
    "CRI": (64, 0.971), "DEU": (64, 0.300), "HUN": (64, 0.972),
    "KOR": (64, 1.062), "POL": (64, 1.153), "TUR": (64, 0.977),
    "USA": (64, 0.824)}
_BASE_TESTS = dict(media_q=1.171, mediana_q=1.065, sd_q=0.303,
                   media_l=1.002, mediana_l=0.975, sd_l=0.343,
                   dif=0.169, t=0.976, p_t=0.354, p_mw=0.254)
# La sensibilidad que declara la nota al pie: los MISMOS cinco de base fija
# contra los VEINTE encadenados del panel de 21 (sin emparejar por nivel de
# desarrollo). La diferencia es mayor y sigue sin ser significativa; la nota
# lo dice y por tanto la cifra también se congela.
_BASE_TESTS_PANEL = dict(n_l=20, dif=0.254, p_t=0.144, p_mw=0.083)


def momentos_base_fija(*, refresh: bool = False) -> pd.DataFrame:
    """σ(c)/σ(y) del ciclo HP en la ventana COMÚN 2004Q1–2019Q4, por base de precios.

    Grupo Q: los cinco países que la OCDE publica en base fija (archivo
    congelado ``oecd_qna_base_fija_Q.csv``). Grupo L: el grupo de comparación
    declarado en ``_BASE_L_COMPARACION``, leído del mismo cache que usa la
    sección cruzada de 21 países, de modo que las dos láminas no puedan
    discrepar sobre el dato de un país.

    2004Q1 es el primer trimestre que cubre a los cinco (Argentina arranca ahí
    e India un trimestre después). Las dos series de cada país se recortan a la
    ventana ANTES de filtrar, como manda la convención del curso.
    """
    ruta = ruta_dato(_BASE_FIJA_ARCHIVO)
    if not ruta.exists():
        raise RuntimeError(
            f"falta {ruta.name}: snapshot congelado de la consulta QNA con "
            "PRICE_BASE=Q, sin ruta de descarga en vivo")
    q = pd.read_csv(ruta)
    q["date"] = pd.PeriodIndex(
        q["periodo"].astype(str).str.replace("-Q", "Q", regex=False),
        freq="Q").to_timestamp(how="start")
    if tuple(sorted(q["code"].unique())) != tuple(sorted(_BASE_FIJA_Q)):
        raise RuntimeError(
            "la lámina afirma que la OCDE publica base fija para "
            f"{list(_BASE_FIJA_Q)} y el archivo trae "
            f"{sorted(q['code'].unique())}")
    if set(q["price_base"]) != {"Q"}:
        raise RuntimeError("el archivo de base fija trae otra base de precios")

    ag = qna_ag_hogares(refresh=refresh)
    base_ag = ag.groupby("code")["price_base"].first()
    # Ningún país publica las dos bases: el único que aparece en las dos
    # fuentes es México, y en las dos sale en Q. Si alguna vez apareciera con
    # L, la comparación intra-país sería posible y esta lámina cambiaría.
    dobles = [c for c in _BASE_FIJA_Q if base_ag.get(c) == "L"]
    if dobles:
        raise RuntimeError(
            f"{dobles} aparece(n) ahora con base encadenada además de la "
            "fija: la comparación intra-país que la lámina declara imposible "
            "ya sería posible")
    faltan = [c for c in _BASE_L_COMPARACION if base_ag.get(c) != "L"]
    if faltan:
        raise RuntimeError(
            f"el grupo de comparación encadenado perdió a {faltan} "
            "(sin volúmenes L en oecd_qna_ag_hogares.csv)")

    filas = []
    for code in _BASE_FIJA_Q:
        p = (q[q["code"] == code]
             .pivot_table(index="date", columns="variable", values="valor")
             .loc[_BASE_FIJA_INI:_BASE_FIJA_FIN, ["conh_vol", "gdp_vol"]]
             .dropna())
        cy = _ciclo(100.0 * np.log(p["gdp_vol"]), "HP")
        cc = _ciclo(100.0 * np.log(p["conh_vol"]), "HP")
        filas.append({"code": code, "base": "Q", "n": len(p),
                      "sigma_y": float(cy.std(ddof=1)),
                      "sigma_c": float(cc.std(ddof=1)),
                      "ratio": float(cc.std(ddof=1) / cy.std(ddof=1))})
    for code in _BASE_L_COMPARACION:
        sub = ag[ag["code"] == code]
        p = ((100.0 * sub.pivot_table(index="date", columns="variable",
                                      values="value"))
             .loc[_BASE_FIJA_INI:_BASE_FIJA_FIN,
                  ["log_conh_real", "log_gdp_real"]].dropna())
        cy = _ciclo(p["log_gdp_real"], "HP")
        cc = _ciclo(p["log_conh_real"], "HP")
        filas.append({"code": code, "base": "L", "n": len(p),
                      "sigma_y": float(cy.std(ddof=1)),
                      "sigma_c": float(cc.std(ddof=1)),
                      "ratio": float(cc.std(ddof=1) / cy.std(ddof=1))})
    d = pd.DataFrame(filas)

    malas = [f"{r.code}: n={r.n} ratio={r.ratio:.3f} (congelado "
             f"n={_BASE_CONGELADO[r.code][0]} "
             f"ratio={_BASE_CONGELADO[r.code][1]:.3f})"
             for r in d.itertuples()
             if (r.n != _BASE_CONGELADO[r.code][0]
                 or abs(r.ratio - _BASE_CONGELADO[r.code][1]) > 0.001)]
    if malas:
        raise RuntimeError(
            "los cocientes de la comparación base fija / encadenado ya no "
            "reproducen lo congelado el 7-ago-2026 — " + "; ".join(malas))
    return d


def pruebas_base_fija(d: pd.DataFrame) -> dict:
    """Diferencia de medias Q−L con Welch y Mann–Whitney, y su guardia.

    Se calcula aparte para que la figura no pueda rotular un p-valor distinto
    del que produce el dato que dibuja.
    """
    from scipy import stats
    a = d.loc[d["base"] == "Q", "ratio"].to_numpy()
    b = d.loc[d["base"] == "L", "ratio"].to_numpy()
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    obs = dict(media_q=float(a.mean()), mediana_q=float(np.median(a)),
               sd_q=float(a.std(ddof=1)), media_l=float(b.mean()),
               mediana_l=float(np.median(b)), sd_l=float(b.std(ddof=1)),
               dif=float(a.mean() - b.mean()), t=float(t.statistic),
               p_t=float(t.pvalue), p_mw=float(u.pvalue))
    malas = [f"{k}: {obs[k]:.4f} (congelado {v:.3f})"
             for k, v in _BASE_TESTS.items() if abs(obs[k] - v) > 0.001]
    if malas:
        raise RuntimeError(
            "las pruebas de base fija vs encadenado ya no reproducen lo "
            "congelado el 7-ago-2026 — " + "; ".join(malas))
    return obs


def sensibilidad_base_panel(*, refresh: bool = False) -> dict:
    """La misma comparación contra los VEINTE encadenados del panel de 21.

    Es la sensibilidad que declara la nota al pie de la figura: sin emparejar
    por nivel de desarrollo la diferencia crece y sigue sin ser significativa,
    de modo que el grupo emparejado que dibuja la lámina es el test MÁS
    exigente, no el más favorable.
    """
    from scipy import stats
    d = momentos_base_fija(refresh=refresh)
    ag = qna_ag_hogares(refresh=refresh)
    a = d.loc[d["base"] == "Q", "ratio"].to_numpy()
    ratios = []
    for code, sub in ag.groupby("code"):
        if sub["price_base"].iloc[0] != "L":
            continue
        p = ((100.0 * sub.pivot_table(index="date", columns="variable",
                                      values="value"))
             .loc[_BASE_FIJA_INI:_BASE_FIJA_FIN,
                  ["log_conh_real", "log_gdp_real"]].dropna())
        cy = _ciclo(p["log_gdp_real"], "HP")
        cc = _ciclo(p["log_conh_real"], "HP")
        ratios.append(float(cc.std(ddof=1) / cy.std(ddof=1)))
    b = np.asarray(ratios)
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    obs = dict(n_l=len(b), dif=float(a.mean() - b.mean()),
               p_t=float(t.pvalue), p_mw=float(u.pvalue))
    malas = [f"{k}: {obs[k]} (congelado {v})"
             for k, v in _BASE_TESTS_PANEL.items()
             if (obs[k] != v if k == "n_l" else abs(obs[k] - v) > 0.001)]
    if malas:
        raise RuntimeError(
            "la sensibilidad al panel completo que declara la nota al pie ya "
            "no reproduce lo congelado el 7-ago-2026 — " + "; ".join(malas))
    return obs


# ranura: media  usos: Slides07mav.tex (marco 39, «¿La base fija infla el cociente? Con cinco países no se puede saber»); Slides01mav.tex (marco 17, «El PIB real es un índice encadenado, no una suma de cantidades»)
def fig_base_fija_vs_encadenado(refresh: bool = False) -> None:
    """49. σ(c)/σ(y) de los cinco países de base fija contra diez encadenados.

    La lámina hermana declara que México es el único de sus 21 países medido
    en base fija y deja abierta la pregunta: ¿la base explica parte de la
    diferencia? Con los otros cuatro países que la OCDE publica en base fija
    (ARG, IDN, IND, ZAF) la respuesta honesta es que NO se puede saber: el
    signo es el que predice la teoría del índice (+0.169 de diferencia de
    medias), pero con n=5 no se distingue del ruido (Welch p=0.354,
    Mann–Whitney p=0.254). Además los cinco son emergentes y ninguno publica
    las dos bases, de modo que base de precios, capacidad estadística y nivel
    de desarrollo no son separables aquí. Es un problema de COMPARABILIDAD
    declarada, no un sesgo medido.

    DIBUJO: nube de puntos por grupo a ranura «media», cada país con su
    código junto al marcador (a 6.5 pt: quince códigos en 2.65 pulgadas) y
    la media del grupo como barra en I en el margen izquierdo; sin título,
    sin bloque de estadísticos ni nota de fuente (los tests y la fuente van
    en la lámina).
    """
    d = momentos_base_fija(refresh=refresh)
    st = pruebas_base_fija(d)
    # La sensibilidad (los 20 encadenados del panel) ya no se escribe en la
    # figura —va en la lámina—, pero se sigue calculando: su amarre con lo
    # congelado es parte de la verificación de esta lámina.
    sens = sensibilidad_base_panel(refresh=refresh)

    # Columnas deterministas: dos puntos comparten columna solo si están lo
    # bastante separados en vertical para que sus etiquetas no se pisen.
    # Unidades de x: una columna (marcador + código) mide PASO.
    BASE_X = {"Q": 0.0, "L": 2.90}
    PASO, UMBRAL = 1.0, 0.075
    pos, ncols = {}, {}
    for grupo in ("Q", "L"):
        cols: list[list[float]] = []
        for r in (d[d["base"] == grupo].sort_values("ratio")
                  .itertuples()):
            for j, col in enumerate(cols):
                if abs(r.ratio - col[-1]) >= UMBRAL:
                    col.append(r.ratio)
                    pos[r.code] = BASE_X[grupo] + j * PASO
                    break
            else:
                cols.append([r.ratio])
                pos[r.code] = BASE_X[grupo] + (len(cols) - 1) * PASO
        ncols[grupo] = len(cols)
        if len(cols) > 3:
            raise RuntimeError(
                f"el grupo {grupo} necesita {len(cols)} columnas y la figura "
                "solo tiene sitio para tres — reajustar PASO/UMBRAL y xlim")

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    ax.axhline(1.0, color=TINTA, lw=0.9, ls="--", zorder=2)
    ax.annotate("σ(c) = σ(y)", xy=(1.0, 1.0), xycoords=("axes fraction",
                "data"), xytext=(-2, 4), textcoords="offset points",
                color=NOTA, ha="right", va="bottom")

    CODIGO = 6.5        # quince códigos de país en una ranura «media»
    for grupo, media in (("Q", st["media_q"]), ("L", st["media_l"])):
        # La media va en una barra en I dentro del MARGEN izquierdo del grupo
        # (donde no hay nada): una barra que cruzara la nube tacharía las
        # etiquetas de los países cercanos a la media, y en el grupo L
        # coincidiría además con la línea de referencia 1.0 — los topes de la
        # I son los que la distinguen de esa línea.
        x0, xm = BASE_X[grupo] - 0.78, BASE_X[grupo] - 0.32
        ax.hlines(media, x0, xm, color=TINTA, lw=1.8, zorder=3)
        ax.vlines([x0, xm], media - 0.025, media + 0.025, color=TINTA,
                  lw=1.8, zorder=3)
        arriba = grupo == "Q"
        ax.annotate(f"{media:.2f}", xy=((x0 + xm) / 2, media),
                    xytext=(0, 4 if arriba else -4),
                    textcoords="offset points", color=TEXTO, ha="center",
                    va="bottom" if arriba else "top", zorder=6)

    for r in d.itertuples():
        x = pos[r.code]
        es_mex = r.code == "MEX"
        if es_mex:
            ax.plot(x, r.ratio, marker="o", ms=8.0, mfc="none", mec=TINTA,
                    mew=0.8, ls="none", zorder=4)
            ax.plot(x, r.ratio, marker="s", ms=4.2, color=TINTA, ls="none",
                    zorder=5)
        elif r.base == "Q":
            ax.plot(x, r.ratio, marker="s", ms=4.2, mfc=BARRA_COLORES[1],
                    mec=TINTA, mew=0.8, ls="none", zorder=5)
        else:
            ax.plot(x, r.ratio, marker="o", ms=4.2, mfc=FONDO, mec=TINTA,
                    mew=0.9, ls="none", zorder=5)
        t = ax.annotate(r.code, xy=(x, r.ratio), xytext=(6 if es_mex else 3, 0),
                        textcoords="offset points", fontsize=CODIGO,
                        color=TINTA if es_mex else TEXTO, ha="left",
                        va="center",
                        fontweight="bold" if es_mex else "normal",
                        zorder=6)
        # Halo de tarjeta: la discontinua de 1.0 pasa por detrás de los
        # códigos que caen en 0.98–1.00 (CRI, HUN, TUR) en vez de tacharlos.
        t.set_path_effects(_halo(FONDO, 2.0))

    ax.set_xticks([BASE_X["Q"] + PASO * (ncols["Q"] - 1) / 2,
                   BASE_X["L"] + PASO * (ncols["L"] - 1) / 2],
                  [f"Base fija (Q)\nmedia {st['media_q']:.2f}",
                   f"Encadenada (L)\nmedia {st['media_l']:.2f}"])
    ax.grid(axis="x", visible=False)
    # −1.15 y no −0.95: la cifra de la media del grupo Q, centrada sobre su
    # barra en I, se dibujaba encima de la espina del eje.
    ax.set_xlim(-1.15, 6.1)
    ax.set_ylim(0.2, 1.75)
    ax.set_ylabel("σ(c) / σ(y)")
    guardar(fig, "fig_base_fija_vs_encadenado.pdf")



# --- La fórmula del índice: de sospecha declarada a pregunta CERRADA --------
# La lámina anterior deja la base de precios como una hipótesis que la fuente
# no resuelve (ningún país publica las dos bases, así que no hay comparación
# intra-país). Aquí SÍ se resuelve, y por el único camino honesto: se
# RECONSTRUYE el PIB encadenado de México a partir de los componentes del
# gasto en precios corrientes (V) y en precios constantes (Q), con el método
# estándar de Eurostat/OCDE, y se mide cuánto mueve el momento cíclico.
# Respuesta: 0.001. La base de precios NO explica nada del cociente mexicano,
# y la advertencia de comparabilidad de las láminas hermanas pasa de «no se
# puede saber» a «se midió y no es esto».
_CL_ARCHIVO = "oecd_qna_mex_componentes_VQ.csv"
_CL_REF = 2018                     # año de referencia del enlace
# Componentes del gasto y su signo en la identidad. P53 (adquisiciones menos
# cesiones de objetos valiosos) es idénticamente NULO para México y no entra.
_CL_COMPONENTES = (("P3_S1M", +1), ("P3_S13", +1), ("P51G_S1", +1),
                   ("P52_S1", +1), ("P6_S1", +1), ("P7_S1", -1))
_CL_NULOS = ("P53_S1",)
# Los inventarios (P52) cambian de signo dentro de la muestra, así que su
# deflactor implícito V/Q es inestable (y en algún trimestre, absurdo). Se
# deflactan con el deflactor de la FBCF (P51G), que es la práctica habitual.
# La sensibilidad de la CONCLUSIÓN a esa elección se mide y se declara:
# usando en su lugar el deflactor del PIB o el del consumo de hogares, el
# cociente se mueve 0.003 — un orden de magnitud por debajo de cualquier otra
# decisión de la ficha, así que la elección no sostiene el resultado.
_CL_DEFLACTOR_SUSTITUTO = {"P52_S1": "P51G_S1"}
_CL_SENSIBILIDAD_P52 = 0.003
# Validación (1): |diferencia| en el crecimiento anual entre el agregado
# ENCADENADO y el agregado de BASE FIJA construido con LOS MISMOS componentes
# (no contra el B1GQ publicado, que además difiere por la discrepancia
# estadística). Tramos de distancia al año base: (desde, hasta, n, media pp).
_CL_TRAMOS = ((0, 3, 7, 0.067), (4, 8, 9, 0.150),
              (9, 15, 7, 0.225), (16, 40, 8, 0.340))
_CL_VALIDACION = dict(n=31, anio_ini=1995, anio_fin=2025,
                      dif_media=0.197, dif_max=0.567, anio_max=1999,
                      corr_dist=0.545)
# Resultado (2): el efecto del ÍNDICE sobre el momento cíclico, por celda
# (filtro, ventana) -> (n, sigma_y base fija, sigma_y encadenado, sigma_c,
# ratio base fija, ratio encadenado). SIN ajuste estacional: por eso σ(y) es
# mayor que el 1.913 desestacionalizado de la convención canónica. La
# comparación base fija vs encadenado es lo único que se lee aquí y es
# homogénea (misma fuente, mismo ajuste, misma ventana, mismo filtro).
_CL_MOMENTOS = {
    ("HP", "1995Q1–2019Q4"): (100, 2.753, 2.756, 2.691, 0.977, 0.976),
    ("HP", "1994Q1–2025Q4"): (128, 3.583, 3.584, 3.687, 1.029, 1.029),
    ("Hamilton", "1995Q1–2019Q4"): (89, 3.672, 3.677, 3.519, 0.958, 0.957),
    ("Hamilton", "1994Q1–2025Q4"): (117, 4.858, 4.869, 5.212, 1.073, 1.070),
}
_CL_VENTANAS = (("1995-01-01", "2019-10-01", "1995Q1–2019Q4"),
                ("1994-01-01", "2025-10-01", "1994Q1–2025Q4"))


def reconstruir_pib_encadenado_mex(*, refresh: bool = False) -> pd.DataFrame:
    """PIB de México ENCADENADO, reconstruido a mano.

    Laspeyres anual con SOLAPE ANUAL, el método estándar de Eurostat/OCDE.

    Material didáctico: esto es lo que hace un instituto de estadística
    cuando publica «volúmenes encadenados», paso a paso y con los mismos
    datos públicos que tiene cualquiera. México es el único país del panel
    del curso que publica sus volúmenes en BASE FIJA (precios constantes de
    2018), y la pregunta abierta era si esa diferencia de fórmula explica
    algo de su σ(c)/σ(y). Para responderla hay que construir el encadenado
    que México no publica.

    LA IDEA. Un volumen de base fija valora TODOS los años con los precios
    de un único año (2018). Cuanto más lejos queda ese año, peor describen
    esos precios la economía del momento: es el «arrastre de ponderaciones»
    (weight drag). Un volumen encadenado valora cada año con los precios del
    año ANTERIOR y luego pega los tramos. La diferencia entre las dos
    fórmulas es, por construcción, un fenómeno de BAJA FRECUENCIA: una
    deriva lenta del deflactor relativo entre componentes.

    EL MÉTODO, paso a paso (Eurostat/OCDE, «annual overlap»):

      1. Deflactor anual implícito de cada componente i, en el año y:
             Pbar_i,y = (Σ_t V_i,t) / (Σ_t Q_i,t),   t ∈ y
         V = precios corrientes, Q = precios constantes de 2018. Es un
         deflactor ANUAL: se construye con las sumas del año, no trimestre
         a trimestre, para que el ruido estacional no entre en el precio.

      2. Cada trimestre, a precios del AÑO PREVIO (PYP, prices of the
         previous year):
             PYP_i,t = Q_i,t · Pbar_i,{y(t)−1}
         Aquí está toda la diferencia con la base fija: el ponderador que
         multiplica al volumen se REFRESCA cada año.

      3. Agregado a precios del año previo, con los signos de la identidad
         del gasto (importaciones con signo −):
             PYP_t = Σ_i s_i · PYP_i,t

      4. Enlace por SOLAPE ANUAL, con año de referencia 2018. El nivel
         anual encadenado A_y se define recursivamente y el trimestre
         hereda el factor de enlace de su año:
             A_y  = A_{y−1} · (PYP_y / Vagg_{y−1}),   A_2018 = Vagg_2018
             CL_t = PYP_t · (A_{y−1} / Vagg_{y−1}),   t ∈ y
         donde PYP_y = Σ_{t∈y} PYP_t y Vagg_y = Σ_{t∈y} Σ_i s_i V_i,t. Por
         construcción Σ_{t∈y} CL_t = A_y: el trimestral suma al anual, que
         es justamente lo que el «solape anual» garantiza y lo que hace de
         éste el método estándar.

    DOS REGLAS QUE PARECEN DETALLE Y NO LO SON:

      · SOLO AÑOS COMPLETOS. Los pasos 1 y 4 suman los cuatro trimestres de
        un año. 2026 trae un solo trimestre en este congelado, así que su
        «suma anual» sería una cuarta parte de un año y el deflactor y el
        factor de enlace mentirían. Se excluye.
      · EL ENCADENADO ARRANCA UN AÑO TARDE. El paso 2 necesita el deflactor
        del año ANTERIOR, así que 1993 no tiene PYP y la serie encadenada
        empieza en 1994Q1. La ventana máxima homogénea es 1994Q1–2025Q4.

    UN HECHO ÚTIL PARA LEER EL RESULTADO. Para un componente AISLADO, el
    encadenamiento por solape anual reproduce exactamente su volumen de base
    fija salvo un factor de escala (los deflactores se cancelan al enlazar).
    El consumo de hogares es un componente aislado, de modo que σ(c) es
    IDÉNTICA bajo las dos fórmulas: todo el efecto sobre σ(c)/σ(y) pasa por
    σ(y). La función lo comprueba y aborta si deja de cumplirse.

    Devuelve un DataFrame trimestral indexado por fecha con:
        pib_base_fija   Σ_i s_i · Q_i,t — el agregado de BASE FIJA construido
                        con LOS MISMOS componentes (el término de comparación
                        homogéneo; NO es el B1GQ publicado)
        pib_encadenado  CL_t del paso 4
        consumo         P3_S1M en volumen (base fija 2018)
        pyp             PYP_t del paso 3, a precios del año previo
        pib_publicado   B1GQ_S1 en volumen, para contrastar la identidad
        anio            año calendario
    Todo en millones de pesos, SIN ajuste estacional.

    GUARDIA. Aborta si la validación de la reconstrucción deja de reproducir
    lo verificado el 7-ago-2026: |diferencia| media en el crecimiento anual
    ≈ 0.197 pp, máxima ≈ 0.567 pp, las cuatro medias por tramo de distancia
    al año base, y corr(|diferencia|, distancia) positiva y > 0.4. Esa firma
    ES la prueba de que la reconstrucción está bien hecha: encadenado y base
    fija tienen que coincidir cerca de 2018 y divergir al alejarse, porque
    eso es lo que dice la teoría del índice.

    ``refresh`` se acepta por uniformidad del registro de figuras pero se
    ignora: el archivo es un snapshot congelado de la consulta SDMX
    declarada en _FICHAS y no tiene ruta de descarga en vivo.
    """
    ruta = ruta_dato(_CL_ARCHIVO)
    if not ruta.exists():
        raise RuntimeError(
            f"falta {ruta.name}: snapshot congelado de la consulta QNA de "
            "México con PRICE_BASE en {V,Q}, sin ruta de descarga en vivo")
    d = pd.read_csv(ruta)
    d["date"] = pd.to_datetime(d["date"])
    V = d[d["price_base"] == "V"].pivot_table(index="date", columns="variable",
                                              values="valor")
    Q = d[d["price_base"] == "Q"].pivot_table(index="date", columns="variable",
                                              values="valor")
    piezas = [c for c, _ in _CL_COMPONENTES] + ["B1GQ_S1"]
    faltan = [c for c in piezas if c not in V.columns or c not in Q.columns]
    if faltan:
        raise RuntimeError(
            f"{ruta.name} no trae {faltan} en las dos bases de precios: la "
            "reconstrucción necesita V y Q de cada componente")
    # P53 se declara nulo en la nota al pie de la figura; si dejara de serlo
    # habría que meterlo en la identidad y la nota mentiría.
    for c in _CL_NULOS:
        if c in d["variable"].values and d.loc[d["variable"] == c,
                                               "valor"].abs().max() > 0.0:
            raise RuntimeError(
                f"{c} ya no es idénticamente nulo para México: entra en la "
                "identidad del gasto y la figura lo declara nulo")

    # Solo años COMPLETOS (cuatro trimestres en las dos bases de precios).
    n_q = pd.concat([V.groupby(V.index.year).size(),
                     Q.groupby(Q.index.year).size()], axis=1).min(axis=1)
    completos = set(n_q[n_q == 4].index)
    V = V[[a in completos for a in V.index.year]]
    Q = Q[[a in completos for a in Q.index.year]]
    anio = V.index.year

    # 1. deflactor anual implícito de cada componente
    Pbar = V.groupby(anio).sum() / Q.groupby(anio).sum()

    # 2. cada trimestre a precios del año PREVIO
    PYP = pd.DataFrame(index=V.index, dtype=float)
    for c, _ in _CL_COMPONENTES:
        p_prev = Pbar[_CL_DEFLACTOR_SUSTITUTO.get(c, c)].reindex(
            anio - 1).to_numpy()
        PYP[c] = Q[c].to_numpy() * p_prev

    # 3. agregados: a precios del año previo, corriente y de base fija
    pyp = sum(s * PYP[c] for c, s in _CL_COMPONENTES).dropna()
    vagg = sum(s * V[c] for c, s in _CL_COMPONENTES)
    bf = sum(s * Q[c] for c, s in _CL_COMPONENTES)
    vagg_a = vagg.groupby(anio).sum()
    pyp_a = pyp.groupby(pyp.index.year).sum()
    anios = sorted(pyp_a.index)
    if _CL_REF not in anios:
        raise RuntimeError(f"el año de referencia {_CL_REF} no está en la "
                           "muestra de años completos")

    # 4. enlace por solape anual, anclado en el año de referencia
    A = {_CL_REF: float(vagg_a.loc[_CL_REF])}
    for y in range(_CL_REF + 1, anios[-1] + 1):
        A[y] = A[y - 1] * float(pyp_a.loc[y] / vagg_a.loc[y - 1])
    for y in range(_CL_REF - 1, anios[0] - 2, -1):
        A[y] = A[y + 1] * float(vagg_a.loc[y] / pyp_a.loc[y + 1])
    cl = pd.Series(index=pyp.index, dtype=float)
    for y in anios:
        m = pyp.index.year == y
        cl[m] = pyp[m] * (A[y - 1] / float(vagg_a.loc[y - 1]))
    # El solape anual EXIGE que el trimestral sume al anual; si no, el enlace
    # está mal escrito y todo lo que sigue es ruido.
    suma = cl.groupby(cl.index.year).sum()
    error = max(abs(float(suma.loc[y]) / A[y] - 1.0) for y in anios)
    if error > 1e-9:
        raise RuntimeError(
            f"el enlace no cierra: Σ_t CL_t difiere de A_y en {error:.2e} "
            "(el solape anual obliga a que coincidan)")

    out = pd.DataFrame({"pib_base_fija": bf.reindex(cl.index),
                        "pib_encadenado": cl,
                        "consumo": Q["P3_S1M"].reindex(cl.index),
                        "pyp": pyp,
                        "pib_publicado": Q["B1GQ_S1"].reindex(cl.index)})
    out["anio"] = out.index.year
    out = out.dropna()

    # Comprobación del hecho didáctico: encadenar UN componente reproduce su
    # volumen de base fija salvo escala, así que σ(c) no depende de la fórmula.
    c_pyp = (Q["P3_S1M"] * Pbar["P3_S1M"].reindex(anio - 1).to_numpy()).dropna()
    c_va = V["P3_S1M"].groupby(anio).sum()
    c_pa = c_pyp.groupby(c_pyp.index.year).sum()
    Ac = {_CL_REF: float(c_va.loc[_CL_REF])}
    for y in range(_CL_REF + 1, anios[-1] + 1):
        Ac[y] = Ac[y - 1] * float(c_pa.loc[y] / c_va.loc[y - 1])
    for y in range(_CL_REF - 1, anios[0] - 2, -1):
        Ac[y] = Ac[y + 1] * float(c_va.loc[y] / c_pa.loc[y + 1])
    c_cl = pd.Series(index=c_pyp.index, dtype=float)
    for y in anios:
        m = c_pyp.index.year == y
        c_cl[m] = c_pyp[m] * (Ac[y - 1] / float(c_va.loc[y - 1]))
    razon = (c_cl / Q["P3_S1M"].reindex(c_cl.index)).dropna()
    if float(razon.max() / razon.min() - 1.0) > 1e-9:
        raise RuntimeError(
            "encadenar el consumo de hogares ya NO reproduce su volumen de "
            "base fija salvo escala: σ(c) dejaría de ser idéntica bajo las "
            "dos fórmulas y la figura afirma que lo es")

    validacion_encadenado_mex(out)   # guardia (1): la firma del arrastre
    return out


def validacion_encadenado_mex(d: pd.DataFrame) -> pd.DataFrame:
    """Validación (1): |diferencia| en el crecimiento ANUAL, por distancia a 2018.

    Compara el agregado ENCADENADO contra el agregado de BASE FIJA construido
    con LOS MISMOS componentes — no contra el B1GQ publicado, que además
    difiere por la discrepancia estadística. Si la reconstrucción está bien
    hecha, las dos fórmulas tienen que COINCIDIR cerca del año de referencia
    y DIVERGIR al alejarse: eso es el arrastre de ponderaciones y es lo único
    que valida el ejercicio (no hay una serie oficial contra la cual cotejar,
    porque México justamente no publica la encadenada).

    Devuelve un renglón por año con el crecimiento anual bajo las dos
    fórmulas, su |diferencia| en puntos porcentuales y la distancia al año
    base. Aborta si se aparta de lo verificado el 7-ago-2026.
    """
    a_cl = d.groupby("anio")["pib_encadenado"].sum()
    a_bf = d.groupby("anio")["pib_base_fija"].sum()
    t = pd.DataFrame({"g_encadenado": 100.0 * np.log(a_cl).diff(),
                      "g_base_fija": 100.0 * np.log(a_bf).diff()}).dropna()
    t["dif"] = (t["g_encadenado"] - t["g_base_fija"]).abs()
    t["dist"] = np.abs(t.index - _CL_REF)
    t["tramo"] = [next(i for i, (a, b, _, _) in enumerate(_CL_TRAMOS)
                       if a <= v <= b) for v in t["dist"]]

    f = _CL_VALIDACION
    obs = {"n": len(t), "anio_ini": int(t.index.min()),
           "anio_fin": int(t.index.max()),
           "dif_media": float(t["dif"].mean()),
           "dif_max": float(t["dif"].max()),
           "anio_max": int(t["dif"].idxmax()),
           "corr_dist": float(np.corrcoef(t["dif"], t["dist"])[0, 1])}
    malas = [f"{k}: {obs[k]} (congelado {f[k]})" for k in obs
             if (abs(obs[k] - f[k]) > 0.001 if isinstance(f[k], float)
                 else obs[k] != f[k])]
    for i, (a, b, n_t, m_t) in enumerate(_CL_TRAMOS):
        g = t[t["tramo"] == i]
        if len(g) != n_t or abs(float(g["dif"].mean()) - m_t) > 0.001:
            malas.append(f"tramo {a}-{b}: n={len(g)} "
                         f"media={g['dif'].mean():.3f} (congelado n={n_t} "
                         f"media={m_t:.3f})")
    # La firma cualitativa, además de las cifras: sin correlación positiva y
    # fuerte con la distancia al año base, la reconstrucción no está validada.
    if not obs["corr_dist"] > 0.4:
        malas.append(f"corr(|dif|, distancia a {_CL_REF}) = "
                     f"{obs['corr_dist']:.3f}: sin la firma del arrastre de "
                     "ponderaciones la reconstrucción no queda validada")
    if malas:
        raise RuntimeError(
            "la reconstrucción del encadenado de México ya no reproduce la "
            "validación congelada el 7-ago-2026 — " + "; ".join(malas))
    return t


def momentos_encadenado_mex(d: pd.DataFrame) -> pd.DataFrame:
    """Resultado (2): σ(y) y σ(c)/σ(y) bajo las DOS fórmulas, cuatro celdas.

    Dos filtros (HP λ=1600 y Hamilton 8,4) × dos ventanas (la canónica del
    curso y la máxima homogénea que permite la reconstrucción). Las series se
    recortan a la ventana ANTES de filtrar, como manda la convención. σ(c) es
    la misma en las dos columnas por el hecho que comprueba
    ``reconstruir_pib_encadenado_mex``: encadenar un componente aislado
    reproduce su volumen de base fija salvo escala.

    SIN ajuste estacional — la consulta por componentes con PRICE_BASE en
    {V,Q} solo existe en bruto —, así que estas σ NO son comparables con el
    1.913 desestacionalizado de la convención canónica. Lo que sí es
    homogéneo, y es lo único que se lee aquí, es la comparación entre las dos
    columnas: misma fuente, mismo ajuste, misma ventana, mismo filtro.
    """
    filas = []
    for ini, fin, etiqueta in _CL_VENTANAS:
        p = d.loc[ini:fin, ["pib_base_fija", "pib_encadenado",
                            "consumo"]].dropna()
        for filtro in ("HP", "Hamilton"):
            cy_bf = _ciclo(100.0 * np.log(p["pib_base_fija"]), filtro)
            cy_cl = _ciclo(100.0 * np.log(p["pib_encadenado"]), filtro)
            cc = _ciclo(100.0 * np.log(p["consumo"]), filtro)
            sy_bf = float(cy_bf.std(ddof=1))
            sy_cl = float(cy_cl.std(ddof=1))
            sc = float(cc.std(ddof=1))
            filas.append({"filtro": filtro, "ventana": etiqueta,
                          "n": len(cy_bf), "sigma_y_bf": sy_bf,
                          "sigma_y_cl": sy_cl, "sigma_c": sc,
                          "ratio_bf": sc / sy_bf, "ratio_cl": sc / sy_cl,
                          "efecto": sc / sy_cl - sc / sy_bf})
    m = pd.DataFrame(filas)

    malas = []
    for r in m.itertuples():
        f = _CL_MOMENTOS.get((r.filtro, r.ventana))
        if f is None:
            malas.append(f"celda {r.filtro}/{r.ventana} sin valor congelado")
            continue
        obs = (r.n, r.sigma_y_bf, r.sigma_y_cl, r.sigma_c, r.ratio_bf,
               r.ratio_cl)
        if (obs[0] != f[0]
                or any(abs(o - v) > 0.001 for o, v in zip(obs[1:], f[1:]))):
            malas.append(
                f"{r.filtro}/{r.ventana}: n={r.n} σy {r.sigma_y_bf:.3f}/"
                f"{r.sigma_y_cl:.3f} σc {r.sigma_c:.3f} r {r.ratio_bf:.3f}/"
                f"{r.ratio_cl:.3f} (congelado {f})")
    if abs(m["efecto"]).max() > 0.01:
        malas.append(
            f"el efecto máximo del índice sobre el cociente es "
            f"{abs(m['efecto']).max():.4f}: la figura afirma que es "
            "despreciable y dejaría de serlo")
    if malas:
        raise RuntimeError(
            "los momentos base fija vs encadenado ya no reproducen lo "
            "congelado el 7-ago-2026 — " + "; ".join(malas))
    return m


# ranura: ancha_baja  usos: Slides07mav.tex (marco 40, «El contrafactual no se observa: se construye. El PIB encadenado de México, reconstruido»)
def fig_mex_encadenado_vs_base_fija(refresh: bool = False) -> None:
    """50. El encadenado reconstruido de México: mueve el nivel, no el ciclo.

    Panel A valida la reconstrucción: la |diferencia| en el crecimiento anual
    entre las dos fórmulas crece monótonamente con la distancia al año base
    2018 (0.067 → 0.150 → 0.225 → 0.340 pp por tramo, corr +0.55). Ésa es la
    FIRMA del arrastre de ponderaciones y es lo que prueba que el ejercicio
    está bien hecho: sin serie oficial contra la cual cotejar (México no
    publica encadenado), la teoría del índice es el único juez.

    Panel B da el resultado: sobre el componente cíclico las dos fórmulas son
    indistinguibles. El arrastre de ponderaciones es una deriva LENTA del
    deflactor relativo, y el filtro se la lleva como tendencia. Por eso mueve
    el crecimiento anual hasta 0.57 pp y el cociente σ(c)/σ(y) apenas 0.001.

    DIBUJO: dos paneles a ranura «ancha_baja» (todo el ancho y poca altura:
    la lámina lleva cuatro párrafos debajo) con títulos cortos (A/B); las
    dos series del panel B terminan en el MISMO punto —ése es el mensaje—,
    así que llevan una sola etiqueta y no leyenda. Sin suptítulo ni nota de
    fuente: método y cifras van en la lámina.
    """
    import matplotlib.dates as mdates

    d = reconstruir_pib_encadenado_mex(refresh=refresh)
    t = validacion_encadenado_mex(d)
    m = momentos_encadenado_mex(d)
    fila = m[(m["filtro"] == "HP") & (m["ventana"] == "1995Q1–2019Q4")].iloc[0]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=LAMINA["ancha_baja"],
                                   layout="constrained")

    # --- Panel A: la validación ------------------------------------------
    # Franjas alternas para que los cuatro tramos se lean sin líneas verticales.
    x_min, x_max = -0.7, float(t["dist"].max()) + 0.8
    for i, (a, b, _, media) in enumerate(_CL_TRAMOS):
        x0, x1 = a - 0.5, min(b + 0.5, x_max)
        if i % 2 == 0:
            axA.axvspan(min(x0, x_min) if a == 0 else x0, x1, color=RECESION,
                        zorder=0)
        axA.hlines(media, x0, x1, color=TINTA, lw=1.8, zorder=4)
        # La cifra va en la CABECERA de su franja, no junto a la línea: cerca
        # de la media de cada tramo es justo donde caen los puntos.
        axA.annotate(f"{media:.3f}", xy=((max(x0, x_min) + x1) / 2, 0.86),
                     xycoords=("data", "axes fraction"), color=TINTA,
                     ha="center", va="top", zorder=6)
    axA.annotate("media por tramo:", xy=(0.02, 0.99),
                 xycoords="axes fraction", color=NOTA, ha="left", va="top",
                 zorder=6)
    axA.plot(t["dist"], t["dif"], ls="none", marker="o", ms=3.4,
             mfc=FONDO, mec=TINTA, mew=0.9, zorder=3)
    axA.set_xlim(x_min, x_max)
    axA.set_ylim(0.0, 0.90)
    axA.set_yticks([0.0, 0.2, 0.4, 0.6])
    axA.set_xlabel(f"Distancia a {_CL_REF} (años)")
    axA.set_ylabel("|Δ crecimiento anual| (pp)")
    axA.set_title("A. Crecimiento anual")

    # --- Panel B: el resultado -------------------------------------------
    p = d.loc["1995-01-01":"2019-10-01",
              ["pib_base_fija", "pib_encadenado"]].dropna()
    c_bf = _ciclo(100.0 * np.log(p["pib_base_fija"]), "HP")
    c_cl = _ciclo(100.0 * np.log(p["pib_encadenado"]), "HP")
    dif = c_cl - c_bf
    # La diferencia se dibuja en una franja propia PERO A LA MISMA ESCALA: si
    # se reescalara para que se viera, la figura mentiría sobre su tamaño.
    OFFSET = -11.5
    axB.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
    axB.plot(c_bf.index, c_bf.values, **{**S1, "linewidth": 1.1}, zorder=3)
    axB.plot(c_cl.index, c_cl.values, **{**S2, "linewidth": 0.9}, zorder=4)
    axB.axhline(OFFSET, color=SPINE, lw=0.7, ls=":", zorder=2)
    axB.plot(dif.index, OFFSET + dif.values, **{**S1, "linewidth": 1.0},
             zorder=3)
    # Una sola etiqueta para las dos series: terminan en el MISMO punto (que
    # es justamente el mensaje), así que no hay dónde separarlas.
    # Va bajo el ciclo de 1995–2004 (mínimo −4.2 en 2002Q1) y encima de la
    # franja de la diferencia, que ahí no pasa de +0.5 sobre OFFSET.
    axB.annotate("base fija y\nencadenado", xy=(pd.Timestamp("1995-10-01"),
                 -4.8), color=NOTA, ha="left", va="top", zorder=6)
    axB.annotate("diferencia, misma escala", xy=(0.02, OFFSET),
                 xycoords=("axes fraction", "data"), xytext=(0, -4),
                 textcoords="offset points", color=NOTA, ha="left",
                 va="top", zorder=6)
    axB.annotate(f"efecto en σ(c)/σ(y): {abs(fila.efecto):.3f}",
                 xy=(0.02, 0.98), xycoords="axes fraction", color=NOTA,
                 ha="left", va="top", zorder=6)
    axB.set_ylim(-16.0, 10.5)
    axB.set_yticks([-8, -4, 0, 4, 8])
    axB.set_ylabel("Ciclo HP del PIB (%)")
    axB.xaxis.set_major_locator(mdates.YearLocator(5))
    axB.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axB.set_title("B. Ciclo")
    guardar(fig, "fig_mex_encadenado_vs_base_fija.pdf")



# --- La síntesis: la ficha de medición, ordenada por cuánto mueve el número -
# Toda la secuencia de láminas de B1 sobre medición desemboca aquí. Cada
# renglón es UNA decisión de la ficha, con todo lo demás igual, y el efecto
# que tiene sobre σ(c)/σ(y) de México. Los siete se DERIVAN de las funciones
# que dibujan las láminas anteriores —no se teclean— para que ninguna cifra
# de esta síntesis pueda discrepar de la lámina de la que sale.
# (eje, detalle, clave de derivación, lo congelado 7-ago-2026 (bajo, alto))
_DESCOMP = (
    ("SERIE", "consumo de hogares (0.959) o consumo total (0.848)",
     "serie", (0.1112, 0.1112)),
    ("EDICIÓN", "rango del cociente sobre 75 ediciones del mismo dato",
     "edicion", (0.0926, 0.0926)),
    ("VENTANA", "incluir la COVID: 2019Q4 o 2026Q1 (0.959 → 1.050)",
     "covid", (0.0908, 0.0908)),
    ("VENTANA", "incluir 1994, la crisis del Tequila (0.959 → 0.998)",
     "tequila", (0.0386, 0.0386)),
    ("ORDEN", "recortar antes de filtrar, o al revés (look-ahead)",
     "orden", (0.0092, 0.0285)),
    ("FILTRO", "HP (λ=1600) o Hamilton (8,4)", "filtro", (0.0082, 0.0082)),
    ("ÍNDICE", "base fija o encadenado (reconstruido aquí)",
     "indice", (0.0011, 0.0011)),
)
# |0.959 − 1| : lo que dista el número canónico de la frontera que decide la
# respuesta a «¿el consumo mexicano amplifica o suaviza?».
_DESCOMP_A_UNO = 0.041


def descomposicion_medicion(*, refresh: bool = False) -> pd.DataFrame:
    """Cuánto mueve σ(c)/σ(y) de México cada decisión de la ficha de medición.

    Un renglón por decisión, todo lo demás igual, ordenado de mayor a menor
    efecto. Las siete cifras se DERIVAN: seis de ``convenciones_mex`` y
    ``sigma_vintages_mex`` (las láminas de convenciones y de ediciones) y la
    séptima de ``momentos_encadenado_mex`` (la reconstrucción del
    encadenado). Ninguna se teclea, de modo que esta síntesis no puede
    discrepar de la lámina de la que sale.

    DOS PAREJAS QUE HAY QUE EMPAREJAR BIEN. (a) El ORDEN recortar/filtrar se
    compara con muestra de σ IDÉNTICA: la fila «toda la serie» contra la fila
    «la ventana» que tiene su mismo n (104 en HP, 93 en Hamilton). Comparada
    contra la canónica saldría un número mayor, pero estaría mezclando el
    look-ahead con un cambio de muestra. (b) El ÍNDICE se mide SIN ajuste
    estacional, que es la única forma en que existen los componentes en las
    dos bases de precios; el número que entra es la diferencia entre las dos
    columnas de la misma celda (HP, ventana canónica), que sí es homogénea.

    Aborta si alguna cifra o el ORDEN del ranking se apartan de lo congelado.
    """
    cv = convenciones_mex(refresh=refresh)

    def r(serie, filtro, ambito, muestra):
        s = cv[(cv["serie"] == serie) & (cv["filtro"] == filtro)
               & (cv["ambito"] == ambito) & (cv["muestra"] == muestra)]
        if len(s) != 1:
            raise RuntimeError(
                f"la ficha {serie}/{filtro}/{ambito}/{muestra} ya no "
                "identifica una sola fila de convenciones_mex()")
        return float(s["ratio"].iloc[0])

    canon = r("hogares", "HP", "ventana", "1995Q1–2019Q4")
    vint = sigma_vintages_mex(refresh=refresh)
    mom = momentos_encadenado_mex(reconstruir_pib_encadenado_mex(
        refresh=refresh))
    hp19 = mom[(mom["filtro"] == "HP")
               & (mom["ventana"] == "1995Q1–2019Q4")].iloc[0]

    val = {
        "serie": (abs(canon - r("total", "HP", "ventana", "1995Q1–2019Q4")),) * 2,
        "edicion": (float(vint["ratio"].max() - vint["ratio"].min()),) * 2,
        "covid": (abs(r("hogares", "HP", "ventana", "1995Q1–2026Q1")
                      - canon),) * 2,
        "tequila": (abs(r("hogares", "HP", "ventana", "1994Q1–2019Q4")
                        - canon),) * 2,
        # Emparejado por muestra de σ: n=104 (HP) y n=93 (Hamilton).
        "orden": (abs(r("hogares", "HP", "serie", "1994Q1–2019Q4")
                      - r("hogares", "HP", "ventana", "1994Q1–2019Q4")),
                  abs(r("hogares", "Hamilton", "serie", "1996Q4–2019Q4")
                      - r("hogares", "Hamilton", "ventana", "1996Q4–2019Q4"))),
        "filtro": (abs(r("hogares", "Hamilton", "ventana", "1997Q4–2019Q4")
                       - canon),) * 2,
        "indice": (abs(float(hp19["efecto"])),) * 2,
    }

    filas = [{"eje": eje, "detalle": det, "clave": clave,
              "bajo": val[clave][0], "alto": val[clave][1],
              "rango": val[clave][0] != val[clave][1],
              "cong_bajo": cb, "cong_alto": ca}
             for eje, det, clave, (cb, ca) in _DESCOMP]
    d = pd.DataFrame(filas)

    malas = [f"{r_.eje}/{r_.clave}: {r_.bajo:.4f}–{r_.alto:.4f} (congelado "
             f"{r_.cong_bajo:.4f}–{r_.cong_alto:.4f})"
             for r_ in d.itertuples()
             if (abs(r_.bajo - r_.cong_bajo) > 0.0005
                 or abs(r_.alto - r_.cong_alto) > 0.0005)]
    # El ranking ES el mensaje: si el orden cambia, la lámina afirma otra cosa.
    if list(d.sort_values("alto", ascending=False)["clave"]) != list(d["clave"]):
        malas.append(
            "el orden por magnitud cambió: ahora sería "
            f"{list(d.sort_values('alto', ascending=False)['clave'])}")
    if not d["alto"].iloc[-1] < d["alto"].iloc[-2] / 5:
        malas.append(
            f"la fórmula del índice ({d['alto'].iloc[-1]:.4f}) ya no es un "
            "orden de magnitud menor que la decisión que le sigue "
            f"({d['alto'].iloc[-2]:.4f}), que es lo que afirma el título")
    if abs(_DESCOMP_A_UNO - abs(canon - 1.0)) > 0.0005:
        malas.append(f"|canónica − 1| = {abs(canon - 1.0):.4f} (congelado "
                     f"{_DESCOMP_A_UNO:.4f})")
    if malas:
        raise RuntimeError(
            "la descomposición de «la medición importa» ya no reproduce lo "
            "congelado el 7-ago-2026 — " + "; ".join(malas))
    return d


# ranura: ancha_baja  usos: Slides07mav.tex (marco 43, «La ficha de medición, ordenada por cuánto mueve el número cada campo»)
def fig_ficha_medicion_ranking(refresh: bool = False) -> None:
    """51. La síntesis de la secuencia de medición: siete decisiones, ordenadas.

    Cada barra es UNA decisión de la ficha de medición, con todo lo demás
    igual, y mide cuánto mueve σ(c)/σ(y) de México. Tres de las siete lo
    mueven MÁS que los 0.041 que separan al número canónico de 1.0, o sea que
    por sí solas cambian la respuesta a «¿el consumo mexicano amplifica o
    suaviza?». Y la fórmula del índice —la sospechosa inicial, la que
    justificaba la advertencia de comparabilidad— resulta ser la MÁS PEQUEÑA
    de todas, cien veces menor que la elección de serie.

    DIBUJO: una tira a ranura «ancha_baja» (todo el ancho, poca altura: la
    lámina lleva tres párrafos debajo). A la izquierda la ficha —el EJE de la
    decisión en columna propia y, como rótulo del eje, qué cambia—; a la
    derecha las barras con su cifra. Sin título ni nota de fuente: van en la
    lámina.
    """
    d = descomposicion_medicion(refresh=refresh)
    n = len(d)
    y = np.arange(n)[::-1]          # el efecto mayor, arriba

    # Qué cambia, en corto: la cifra de cada alternativa la lleva la lámina.
    detalle = {
        "serie": "hogares o consumo total",
        "edicion": "75 ediciones del dato",
        "covid": "incluir la COVID",
        "tequila": "incluir 1994 (Tequila)",
        "orden": "recortar antes/después",
        "filtro": "HP o Hamilton",
        "indice": "base fija o encadenado",
    }

    fig, ax = plt.subplots(figsize=LAMINA["ancha_baja"])

    # La fila del ÍNDICE se marca con recuadro punteado, no con banda gris: en
    # este mazo la banda gris ya significa «convención canónica».
    ultima = n - 1
    ax.axhspan(y[ultima] - 0.46, y[ultima] + 0.46, facecolor="none",
               edgecolor=NOTA, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.axvline(_DESCOMP_A_UNO, color=TINTA, lw=0.9, ls="--", zorder=5)
    ax.annotate(f"{_DESCOMP_A_UNO:.3f}: lo que dista\nde 1.0 el canónico",
                xy=(0.068, 2.5), color=NOTA, ha="left", va="center",
                zorder=6)

    for k, r in enumerate(d.itertuples()):
        es_indice = r.clave == "indice"
        if r.rango:
            # Barra flotante: el efecto depende del filtro y va de 0.009 a
            # 0.029. Dibujarla desde cero fingiría un valor único.
            ax.barh(y[k], r.alto - r.bajo, left=r.bajo, height=0.62,
                    color=BARRA_COLORES[2], hatch=BARRA_HATCH[1], zorder=3)
            texto = f"{r.bajo:.3f}–{r.alto:.3f}"
        else:
            ax.barh(y[k], r.alto, height=0.62,
                    color=TINTA if es_indice else BARRA_COLORES[1],
                    zorder=3)
            texto = f"{r.alto:.3f}"
        # Fondo de tarjeta en la cifra: la barra de 0.039 termina a dos
        # milésimas de la línea de referencia y el número la cruzaría.
        ax.annotate(texto, xy=(r.alto, y[k]), xytext=(4, 0),
                    textcoords="offset points", color=TINTA, va="center",
                    ha="left", fontweight="bold" if es_indice else "normal",
                    zorder=6, bbox=dict(boxstyle="square,pad=0.12",
                                        facecolor=FONDO, edgecolor="none"))

    # El remate va DENTRO de la fila del índice, que está vacía: sin flecha
    # que cruce la cifra ni bloque suelto que compita con la barra.
    # Arranca en 0.044 (y el eje llega a 0.142): con 0.048 las últimas
    # letras caían fuera del eje y cruzaban el recuadro punteado.
    ax.annotate("la sospechosa inicial: el menor efecto",
                xy=(0.044, y[ultima]), color=NOTA, ha="left", va="center",
                zorder=6)

    # Ficha a la izquierda del eje: el detalle como rótulo del eje (alineado
    # a la derecha, contra las barras) y el EJE de la decisión en una columna
    # propia pegada al borde izquierdo de la figura (x en fracción de figura,
    # y en datos). El margen izquierdo se mide y no se adivina.
    ax.set_yticks(y, [detalle.get(c, e) for c, e in zip(d["clave"], d["eje"])])
    for lab, clave in zip(ax.get_yticklabels(), d["clave"]):
        lab.set_color(TINTA if clave == "indice" else TEXTO)
    ax.tick_params(axis="y", length=0)
    X_EJE = 0.012
    columna = [ax.annotate("Decisión", xy=(X_EJE, n - 0.35),
                           xycoords=("figure fraction", "data"), color=NOTA,
                           ha="left", va="bottom", annotation_clip=False)]
    ax.annotate("Qué cambia", xy=(-0.012, n - 0.35),
                xycoords=("axes fraction", "data"), color=NOTA, ha="right",
                va="bottom", annotation_clip=False)
    for k, (eje, clave) in enumerate(zip(d["eje"], d["clave"])):
        columna.append(ax.annotate(
            eje, xy=(X_EJE, y[k]), xycoords=("figure fraction", "data"),
            color=TINTA, ha="left", va="center", annotation_clip=False,
            fontweight="bold" if clave == "indice" else "normal"))

    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, n + 0.4)
    ax.set_xlim(0.0, 0.142)
    ax.set_xlabel("Cuánto mueve σ(c)/σ(y) de México")

    fig.canvas.draw()
    dpi = fig.dpi
    w_eje = max(a.get_window_extent().width for a in columna) / dpi
    w_rotulo = max(t.get_window_extent().width
                   for t in ax.get_yticklabels()) / dpi
    ancho = fig.get_figwidth()
    izq = (X_EJE * ancho + w_eje + 0.10 + w_rotulo + 0.07) / ancho
    fig.subplots_adjust(left=izq, right=0.975, top=0.97, bottom=0.21)
    guardar(fig, "fig_ficha_medicion_ranking.pdf")



def panel_paro_estatal(*, refresh: bool = False) -> pd.DataFrame:
    """Desempleo estatal mensual SA (FRED {ST}UR, 50 estados + DC), panel largo.

    NOTA: puremacro.fetch.bls_state_panel solo expone agregación
    trimestral (iter_state_urate_q); la figura de IA necesita frecuencia
    MENSUAL, así que se bajan las mismas series FRED {ST}UR una a una
    con fred_series (cache CSV individual + panel combinado).
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "paro_estatal_mensual.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df
    from puremacro.fetch.state_industry_panel import STATE_AI_EXPOSURE_2019
    partes = []
    for st in sorted(STATE_AI_EXPOSURE_2019):
        s = fred_series(f"{st}UR", refresh=refresh)
        partes.append(pd.DataFrame({"code": st, "date": s.index,
                                    "urate": s.values}))
    df = pd.concat(partes, ignore_index=True)
    if df["code"].nunique() < 45:
        raise RuntimeError(
            f"solo {df['code'].nunique()} estados con datos — revisar FRED")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    df.to_csv(cache, index=False)
    print(f"  [guardado] {cache.name} ({df['code'].nunique()} estados)")
    return df


# ranura: dos_tercios  usos: Slides07mav.tex (marco 20, «Evidencia sobre variabilidad en el uso del capital»)
def fig_tcu_indpro(refresh: bool = False) -> None:
    """22. Ciclos de Hamilton de TCU e INDPRO: la utilización es procíclica.

    DIBUJO: ranura «dos_tercios», sin título ni nota de fuente (van en la
    lámina); cada serie se nombra junto a su rasgo propio (el pico de 2022
    de la producción industrial, el fondo de 2020 de la utilización) y ρ se
    anota en NOTA. Bandas grises: recesiones NBER (decirlo en el pie).
    """
    tcu = fred_series("TCU", refresh=refresh)          # ya en % (pp)
    ind = 100.0 * np.log(fred_series("INDPRO", refresh=refresh))
    c_tcu = pd.Series(hamilton_filter(tcu, 24, 12)[0], index=tcu.index)
    c_ind = pd.Series(hamilton_filter(ind, 24, 12)[0], index=ind.index)
    d = pd.concat({"tcu": c_tcu, "ind": c_ind}, axis=1).dropna()
    rho = float(d["tcu"].corr(d["ind"]))
    if not rho > 0.5:
        raise RuntimeError(
            f"la utilización debe ser fuertemente procíclica; ρ = {rho:.2f}")

    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    sombrear_recesiones(ax, desde=d.index.min(), hasta=d.index.max(),
                        refresh=refresh)
    ax.axhline(0.0, color=SPINE, lw=0.8)
    # Protagonista (TCU) en S1; INDPRO acompaña en S2. Series mensuales
    # ruidosas: a la anchura de la ranura se afinan ambas.
    ax.plot(d.index, d["tcu"], **{**S1, "linewidth": 1.1})
    ax.plot(d.index, d["ind"], **{**S2, "linewidth": 0.9})
    # Etiquetas directas en el rasgo propio de cada serie: el pico de 2022
    # es solo de INDPRO y el fondo de 2020 lo marca TCU (la más honda).
    i_ind = d["ind"].loc["2021-01-01":].idxmax()
    ax.annotate("producción\nindustrial", xy=(i_ind, float(d["ind"].loc[i_ind])),
                xytext=(-8, -6), textcoords="offset points", color=TEXTO,
                ha="right", va="top", arrowprops=FLECHA)
    i_tcu = d["tcu"].loc["2020-01-01":"2020-12-31"].idxmin()
    ax.annotate("utilización\ndel capital", xy=(i_tcu, float(d["tcu"].loc[i_tcu])),
                xytext=(-9, 3), textcoords="offset points", color=TINTA,
                ha="right", va="center", arrowprops=FLECHA)
    ax.set_ylabel("Ciclo de Hamilton (pp / %)")
    ax.set_xlim(d.index.min(), d.index.max())
    ax.annotate(f"ρ = {rho:.2f}", xy=(0.02, 0.04), xycoords="axes fraction",
                color=NOTA, ha="left", va="bottom")
    guardar(fig, "fig_tcu_indpro.pdf")



# ranura: ancha_baja. Slides07: valoración accionaria y proyecciones locales.
def fig_q_tobin_lp(refresh: bool = False) -> None:
    """Valoración de las sociedades no financieras e inversión privada de EUA.

    Z.1 S11.1.b (11/06/2026), líneas 44 y 46, en millones de dólares en
    FRED. La línea 47 añade el capital de inversión extranjera directa al
    numerador. GPDIC1 es inversión privada interna bruta real (BEA).
    """
    from puremacro.lp.jorda import lp_hac
    import matplotlib.dates as mdates

    nombres = {"acciones": "NCBEILQ027S", "patrimonio": "TNWMVBSNNCB",
               "inversion": "GPDIC1"}
    datos = pd.concat({k: fred_series(v, refresh=refresh) for k, v in nombres.items()},
                      axis=1, sort=True).loc["1952-01-01":].dropna()
    # La frecuencia es anual hasta 1951. Diferenciar sólo trimestres contiguos.
    if not np.all(np.diff(datos.index.to_period("Q").asi8) == 1):
        raise ValueError("Faltan trimestres en el panel de acciones, patrimonio e inversión.")
    q_acc = datos["acciones"] / datos["patrimonio"]
    panel = pd.DataFrame({"y": 100 * np.log(datos["inversion"]),
                          "x": 100 * np.log(q_acc).diff()}).dropna()
    resultado = lp_hac(panel, "y", "x", horizons=range(13), n_lags=4, alpha=0.10)

    # ¿Cuánto añade x_t al ajuste dentro de muestra a cinco trimestres?
    h = 5
    rezagos = pd.concat([panel.shift(i).add_suffix(f"_{i}") for i in range(1, 5)],
                        axis=1)
    cambio = (panel["y"].shift(-h) - panel["y"].shift(1)).rename("cambio")
    muestra = pd.concat([cambio, panel["x"], rezagos], axis=1).dropna()
    base = np.column_stack([np.ones(len(muestra)), muestra[rezagos.columns]])
    completo = np.column_stack([base, muestra["x"]])
    variacion = np.sum((muestra["cambio"] - muestra["cambio"].mean()) ** 2)
    r2 = []
    for matriz in (base, completo):
        coef, *_ = np.linalg.lstsq(matriz, muestra["cambio"], rcond=None)
        r2.append(1 - np.sum((muestra["cambio"] - matriz @ coef) ** 2) / variacion)
    print(f"  Q_acc: {len(q_acc)} trimestres, media {q_acc.mean():.3f}, "
          f"mediana {q_acc.median():.3f}; h=5, N={len(muestra)}, "
          f"beta={resultado.loc[h, 'beta']:.3f}, "
          f"IC90=[{resultado.loc[h, 'lo']:.3f}, {resultado.loc[h, 'hi']:.3f}], "
          f"R² con rezagos={r2[0]:.3f}, con rezagos y x_t={r2[1]:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha_baja"],
                                   layout="constrained")
    ax1.axhline(1.0, color=SPINE, lw=0.8, ls=":")
    ax1.plot(q_acc.index, q_acc, **{**S1, "linewidth": 1.2})
    for fecha, etiqueta, desplazamiento in (
        ("2000-01-01", "2000T1", (-21, 10)),
        ("2009-01-01", "2009T1", (-8, -13)),
    ):
        trimestre = pd.Timestamp(fecha)
        valor = q_acc.at[trimestre]
        ax1.plot(trimestre, valor, "o", ms=2.6, color=TINTA)
        ax1.annotate(etiqueta, (trimestre, valor), xytext=desplazamiento,
                     textcoords="offset points", ha="center", va="center",
                     fontsize=7.5, color=TINTA, arrowprops={**FLECHA, "shrinkB": 2})
    ax1.set_title("Acciones / patrimonio neto")
    ax1.set_ylabel("Cociente")
    ax1.set_xlim(q_acc.index.min(), q_acc.index.max())
    ax1.xaxis.set_major_locator(mdates.YearLocator(20))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    hs = resultado["h"].to_numpy()
    ax2.fill_between(hs, resultado["lo"], resultado["hi"], color=BANDA, linewidth=0)
    ax2.axhline(0.0, color=SPINE, lw=0.8)
    ax2.plot(hs, resultado["beta"], marker="o", ms=2.5,
             **{**S1, "linewidth": 1.1})
    ax2.set_title("Inversión tras un alza de 1%")
    ax2.set_xlabel("Horizonte (trimestres)")
    ax2.set_ylabel("Cambio acumulado (%)")
    ax2.set_xticks(hs[::2])
    guardar(fig, "fig_q_tobin_lp.pdf")


# ranura: dos_tercios  usos: Slides07mav.tex (marco 33, «La distribución de tasas de inversión: pico de inacción en cero y picos >20%»)
def fig_hist_inversion(refresh: bool = False) -> None:
    """Frecuencias observadas en Cooper y Haltiwanger (2006), cuadro 1, LRD."""
    labels = ["Pico negativo   I/K < −20%", "Inacción   |I/K| < 1%",
              "Pico positivo   I/K > 20%"]
    shares = [1.8, 8.1, 18.6]
    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    bars = ax.barh(labels, shares, color=[NOTA, TEXTO, TINTA], height=.58)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in shares], padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, 22)
    ax.set_xlabel("Porcentaje de las observaciones planta–año")
    ax.grid(axis="y", visible=False)
    guardar(fig, "fig_hist_inversion.pdf")


# ranura: dos_tercios  usos: Slides07mav.tex (marco 54, «σ(c)/σ(y) por país, 1995–2025: dónde cae México»)
def fig_ag_sigma_cy(refresh: bool = False) -> None:
    """24. σ(Δlog c)/σ(Δlog y) por país, 1995–2025: ¿sobrevive AG?

    NOTA de resultado (sondeado antes de fijar el título): con la ventana
    1995–2025 el hecho AG NO sobrevive nítidamente — MEX queda por debajo
    de 1 (su PIB trimestral es volatilísimo: 1995, 2009, 2020) y varios
    avanzados quedan por encima por el COVID. La figura lo muestra tal
    cual: el mazo B1 lo plantea explícitamente como pregunta abierta y el
    entregable del alumno es confrontarlo con García-Cicco–Pancrazi–Uribe.

    DIBUJO: ranura «dos_tercios», sin título ni nota de fuente; 21 países
    en barras horizontales, así que los códigos van a 6.5 pt (única
    excepción al cuerpo del perfil). MEX en tinta, USA y CAN en grises
    escalonados, con su valor anotado. El asterisco mantiene la clasificación
    del panel comparativo del mazo B1 (Corea entre los emergentes).
    """
    df = qna_ag_hogares(refresh=refresh)
    filas = []
    for code in _AG_PAISES:
        es_emergente = code in _SOE_EMERGENTES
        sub = df[df["code"] == code].pivot_table(
            index="date", columns="variable", values="value")
        if not {"log_conh_real", "log_gdp_real"} <= set(sub.columns):
            print(f"  [aviso] {code} sin C de hogares o PIB — omitido")
            continue
        g = (100.0 * sub[["log_conh_real", "log_gdp_real"]].diff()).dropna()
        g = g.loc["1995-01-01":"2025-12-31"]
        if len(g) < 60:
            print(f"  [aviso] {code} con muestra corta ({len(g)}) — omitido")
            continue
        filas.append({
            "code": code, "emergente": es_emergente,
            "ratio": g["log_conh_real"].std() / g["log_gdp_real"].std()})
    d = pd.DataFrame(filas).sort_values("ratio").reset_index(drop=True)

    from matplotlib import patheffects

    # MEX (el protagonista) en tinta; USA y CAN, los comparadores
    # norteamericanos, en grises escalonados; el resto en el gris claro.
    colores = {"MEX": TINTA, "USA": BARRA_COLORES[1], "CAN": BARRA_COLORES[2]}
    barras = [colores.get(c, BARRA_COLORES[3]) for c in d["code"]]
    etiquetas = [c + ("*" if e else "") for c, e in zip(d["code"],
                                                       d["emergente"])]
    ypos = np.arange(len(d))
    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    ax.barh(ypos, d["ratio"], color=barras, height=0.74)
    ax.axvline(1.0, color=SPINE, lw=0.8, ls="--")
    ax.set_yticks(ypos, etiquetas, fontsize=6.5)   # 21 códigos: densos
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.grid(axis="y", visible=False)
    halo = [patheffects.withStroke(linewidth=2.5, foreground=FONDO)]
    for code in ("MEX", "CAN", "USA"):
        k = d.index[d["code"] == code]
        if len(k):
            k = int(k[0])
            t = ax.annotate(f"{d.loc[k, 'ratio']:.2f}",
                            xy=(d.loc[k, "ratio"], k), xytext=(5, 0),
                            textcoords="offset points", color=TINTA,
                            va="center")
            t.set_path_effects(halo)
    # Rótulo de la línea de 1 por encima del eje (arriba todas las barras
    # la cruzan).
    ax.annotate("σ(c) = σ(y)", xy=(1.0, len(d) - 0.3), xytext=(0, 1),
                textcoords="offset points", color=NOTA, ha="center",
                va="bottom", annotation_clip=False)
    # Esquina inferior derecha: la única zona sin barras (las filas de
    # abajo son las de cociente más bajo).
    # Halo de tarjeta: la discontinua de 1.0 pasa por detrás de la nota en
    # vez de tachar la «M» (mismo recurso que en fig_soe_ratio_seccion_cruzada).
    nota = ax.annotate("* emergentes",
                       xy=(0.98, 0.02), xycoords="axes fraction",
                       color=NOTA, va="bottom", ha="right", linespacing=1.05)
    nota.set_path_effects(halo)
    ax.set_xlabel("σ(Δlog c) / σ(Δlog y), trimestral")
    guardar(fig, "fig_ag_sigma_cy.pdf")



# ranura: media  usos: Slides08mav.tex (marco 9, «Ejercicio (10 min): ¿es contracíclico el margen?»)
def fig_margen_ciclico(refresh: bool = False) -> None:
    """25. Ciclo del margen (−ciclo del log labor share) vs ciclo del PIB.

    DIBUJO: ranura «media», sin título ni nota de fuente; etiquetas
    directas junto a un rasgo propio de cada serie y el veredicto (ρ) en
    NOTA. Bandas grises: recesiones NBER.
    """
    ls_ = 100.0 * np.log(fred_series("PRS85006173", refresh=refresh))
    pib = 100.0 * np.log(fred_series("GDPC1", refresh=refresh))
    margen = -pd.Series(hamilton_filter(ls_, 8, 4)[0], index=ls_.index)
    ciclo_y = pd.Series(hamilton_filter(pib, 8, 4)[0], index=pib.index)
    d = pd.concat({"m": margen, "y": ciclo_y}, axis=1).dropna()
    rho = float(d["m"].corr(d["y"]))
    veredicto = ("casi acíclico" if abs(rho) < 0.25
                 else "procíclico" if rho > 0 else "contracíclico")

    import matplotlib.dates as mdates

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    sombrear_recesiones(ax, desde=d.index.min(), hasta=d.index.max(),
                        refresh=refresh)
    ax.axhline(0.0, color=SPINE, lw=0.8)
    # Protagonista (margen) en S1; el PIB acompaña en S2 (afinadas: son
    # ciclos trimestrales ruidosos de 75 años en 2.65 pulgadas).
    ax.plot(d.index, d["m"], **{**S1, "linewidth": 1.0})
    ax.plot(d.index, d["y"], **{**S2, "linewidth": 0.85})
    # Etiquetas en rasgos propios: el pico del margen de 2010 (el PIB está
    # entonces en su fondo) y el fondo del PIB de 2020 (el más hondo).
    i_m = d["m"].loc["2009-01-01":"2011-12-31"].idxmax()
    ax.annotate("margen", xy=(i_m, float(d["m"].loc[i_m])), xytext=(0, 3),
                textcoords="offset points", color=TINTA, ha="center",
                va="bottom")
    i_y = d["y"].loc["2020-01-01":"2020-12-31"].idxmin()
    ax.annotate("PIB", xy=(i_y, float(d["y"].loc[i_y])), xytext=(-5, 0),
                textcoords="offset points", color=TEXTO, ha="right",
                va="center")
    ax.set_ylabel("Ciclo de Hamilton (%)")
    ax.set_xlim(d.index.min(), d.index.max())
    ax.set_ylim(-12.8, 10.0)
    ax.xaxis.set_major_locator(mdates.YearLocator(20))
    ax.annotate(f"{veredicto}: ρ = {menos(f'{rho:+.2f}')}",
                xy=(0.02, 0.03), xycoords="axes fraction", color=NOTA,
                ha="left", va="bottom")
    guardar(fig, "fig_margen_ciclico.pdf")



# ranura: media_alta (dos paneles apilados)  usos: Slides08mav.tex (marco 21, «Abril de 2020: dos países, dos márgenes de ajuste»)
def fig_abril2020_usa_mex(refresh: bool = False) -> None:
    """26. Abril de 2020: desempleo en EUA vs participación en México.

    DIBUJO: dos paneles apilados (mismo eje de fechas) a ranura
    «media_alta», con títulos cortos de panel que llevan la unidad; sin
    suptítulo ni nota de fuente. El punto abierto de abril (ETOE) y el
    hueco de la ENOE van en NOTA; la frecuencia de la serie mexicana
    (``etiqueta_freq``, trimestral en la OCDE) se imprime al pie de la
    consola y la debe decir el pie de la lámina.
    """
    u = fred_series("UNRATE", refresh=refresh).loc["2019-01-01":"2022-12-31"]
    prate, freq_mex = prate_mex_oecd(refresh=refresh)
    prate = prate.loc["2019-01-01":"2022-12-31"].copy()
    # 2020Q2 en la OCDE ya es la ETOE telefónica (no comparable con la
    # ENOE): se enmascara para dibujar el hueco y el punto ETOE de abril
    # se anota a mano (INEGI-ETOE: 47.5%, −12.3 pp vs marzo).
    etoe = prate.loc["2020-04-01":"2020-06-30"].copy()
    prate.loc["2020-04-01":"2020-06-30"] = np.nan

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=LAMINA["media_alta"],
                                   sharex=True, layout="constrained")

    u_mar = float(u.loc["2020-03-01"])
    u_abr = float(u.loc["2020-04-01"])
    # Una sola serie por panel: ambas en S1 (la identidad la dan los
    # títulos de panel, no el tono).
    ax1.plot(u.index, u.values, **{**S1, "linewidth": 1.3})
    ax1.plot([pd.Timestamp("2020-04-01")], [u_abr], marker="o", ms=4,
             ls="-", color=TINTA)
    ax1.annotate(f"abr. 2020: {u_abr:.1f}%\n({u_mar:.1f}% en marzo)",
                 xy=(pd.Timestamp("2020-04-01"), u_abr), xytext=(14, -2),
                 textcoords="offset points", color=TEXTO, va="top",
                 arrowprops=FLECHA)
    ax1.set_title("A. EUA: tasa de desempleo (%)")
    ax1.set_ylim(0, 16.5)

    ax2.plot(prate.index, prate.values, **{**S1, "linewidth": 1.3})
    ax2.plot([pd.Timestamp("2020-04-15")], [47.5], marker="o", ms=4.5,
             ls="-", mfc=FONDO, mew=1.4, color=TINTA)
    ax2.annotate("abr. 2020 (ETOE):\n47.5%, −12.3 pp\nvs marzo",
                 xy=(pd.Timestamp("2020-04-15"), 47.5), xytext=(9, -3),
                 textcoords="offset points", color=TEXTO, ha="left",
                 va="bottom", arrowprops=FLECHA)
    # El hueco se ve solo; el rótulo va en la franja vacía sobre la línea
    # post-2020 (que arranca en 55 y no pasa de 60.5), a la derecha del hueco.
    ax2.annotate("ENOE suspendida", xy=(pd.Timestamp("2020-07-01"), 61.0),
                 color=NOTA, ha="left", va="bottom")
    # La frecuencia de la serie mexicana (trimestral en la OCDE) ya no se
    # rotula: va en el pie de la lámina.
    etiqueta_freq = "mensual" if freq_mex == "M" else "trimestral"
    ax2.set_title("B. México: participación (%)")
    ax2.set_ylim(44.0, 63.6)

    # Ticks anuales: el formateador por defecto amontona "2019-01 2019-07 …".
    anhos = pd.date_range("2019-01-01", "2023-01-01", freq="YS")
    for ax in (ax1, ax2):
        ax.set_xticks(anhos, [str(a.year) for a in anhos])
        ax.set_xlim(pd.Timestamp("2018-10-01"), pd.Timestamp("2023-03-01"))

    guardar(fig, "fig_abril2020_usa_mex.pdf")
    print(f"  [nota] MEX: serie {etiqueta_freq} (decirlo en el pie de la lámina)")
    if freq_mex != "M" and not etoe.empty:
        print(f"  [nota] MEX trimestral; 2020Q2 OCDE (ETOE) = "
              f"{float(etoe.iloc[0]):.1f}% enmascarado en la línea")



# ranura: tercio (dos paneles apilados)  usos: Slides08mav.tex (marco 25, «Los flujos mandan: ¿ins o outs del desempleo?»)
def fig_flujos_cps(refresh: bool = False) -> None:
    """27. p_UE y p_EU mensuales desde los flujos CPS, con recesiones.

    DIBUJO: dos paneles apilados a ranura «tercio» (columna de 0.42),
    con títulos cortos de panel; sin suptítulo ni nota de fuente. Bandas
    grises: recesiones NBER (decirlo en el pie de la lámina).
    """
    p = flujos_cps(refresh=refresh)

    import matplotlib.dates as mdates
    from matplotlib.ticker import MaxNLocator

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=LAMINA["tercio"],
                                   sharex=True, layout="constrained")
    ini, fin = p.index.min(), p.index.max()
    for ax in (ax1, ax2):
        sombrear_recesiones(ax, desde=ini, hasta=fin, refresh=refresh)
        ax.yaxis.set_major_locator(MaxNLocator(3))
    ax1.plot(p.index, p["p_UE"], **{**S1, "linewidth": 0.8})
    ax1.set_title("$p_{UE}$ (U→E)")
    ax2.plot(p.index, p["p_EU"], **{**S1, "linewidth": 0.8})
    ax2.set_title("$p_{EU}$ (E→U)")
    ax2.set_xlim(ini, fin)
    ax2.xaxis.set_major_locator(mdates.YearLocator(10))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    guardar(fig, "fig_flujos_cps.pdf")



# ranura: dos_tercios  usos: Slides08mav.tex (marco 31, «El puzzle, en una imagen: θ̂ se mueve 25 veces más que Â»)
def fig_shimer_puzzle(refresh: bool = False) -> None:
    """28. Puzzle de Shimer: σ(θ̂)/σ(Â) con HP λ=1600, 2001–hoy.

    NOTA: con θ = JTSJOL/UNEMPLOY y esta muestra el cociente sale ≈25,
    por encima del rango clásico de Shimer/Hagedorn–Manovskii con la
    muestra 1951–2003 (≈15–20): el puzzle, si acaso, es mayor. El mazo B2
    ya está alineado con esta figura — su titular dice "los datos piden
    15--25" y el pie atribuye el 15–20 a la literatura y el 25 a este
    ejercicio (Slides08mav.tex:866 y :889).

    DIBUJO: ranura «dos_tercios», sin título ni nota de fuente; etiquetas
    directas junto a cada serie y el cociente en NOTA. Bandas grises:
    recesiones NBER.
    """
    v = fred_series("JTSJOL", refresh=refresh).resample("QS").mean()
    u = fred_series("UNEMPLOY", refresh=refresh).resample("QS").mean()
    a = fred_series("OPHNFB", refresh=refresh)
    theta = 100.0 * np.log(v / u).dropna()
    la = 100.0 * np.log(a).dropna()
    comun = theta.index.intersection(la.index)
    comun = comun[comun >= pd.Timestamp("2001-01-01")]
    tc, _ = hp_filter(theta.loc[comun], 1600.0)
    ac, _ = hp_filter(la.loc[comun], 1600.0)
    ratio = float(tc.std() / ac.std())
    if not 8.0 < ratio < 40.0:
        raise RuntimeError(f"cociente de Shimer fuera de rango: {ratio:.1f}")

    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    sombrear_recesiones(ax, desde=comun.min(), hasta=comun.max(),
                        refresh=refresh)
    ax.axhline(0.0, color=SPINE, lw=0.8)
    # Protagonista (θ̂, la serie salvaje) en S1; Â, casi plana, en S2.
    ax.plot(tc.index, tc.values, **{**S1, "linewidth": 1.3})
    ax.plot(ac.index, ac.values, **{**S2, "linewidth": 1.3})
    # Etiquetas directas a mano: θ̂ junto a su pico post-2020, Â bajo su
    # tramo plano de 2014–2019 (θ̂ está entonces por encima de cero).
    i_pico = tc.loc["2021-01-01":].idxmax()
    ax.annotate("tensión $\\hat\\theta = V/U$",
                xy=(i_pico, float(tc.loc[i_pico])), xytext=(-6, 3),
                textcoords="offset points", color=TINTA, ha="right",
                va="bottom")
    # Â: texto en la zona vacía bajo −55 (θ̂ no baja de −25 en 2012–2019) y
    # flecha vertical en 2016, donde θ̂ está por encima de cero.
    x_a = pd.Timestamp("2016-01-01")
    # En un renglón el texto llegaba hasta 2021 y el desplome de 2020 de θ̂
    # lo cruzaba dos veces; en dos renglones cabe entre 2013 y 2019.
    ax.annotate("productividad $\\hat{A}$\n(casi plana)",
                xy=(x_a, float(ac.loc[x_a])), xytext=(x_a, -68.0),
                textcoords="data", color=TEXTO, ha="center", va="top",
                arrowprops={**FLECHA, "shrinkB": 2})
    ax.annotate(f"$\\sigma(\\hat\\theta)/\\sigma(\\hat{{A}})$ = {ratio:.0f}",
                xy=(0.02, 0.04), xycoords="axes fraction", color=NOTA,
                ha="left", va="bottom")
    ax.set_ylabel("Ciclo HP λ=1600 (%)")
    ax.set_xlim(comun.min(), comun.max())
    ax.set_ylim(-150.0, 65.0)
    guardar(fig, "fig_shimer_puzzle.pdf")



# ranura: media  usos: Slides08mav.tex (marco 34, «Segunda capa: ¿cayó la eficiencia del emparejamiento?»)
def fig_eficiencia_matching(refresh: bool = False) -> None:
    """29. Residuo de eficiencia del matching: ¿cayó A_m tras 2020?

    DIBUJO: ranura «media», sin título ni nota de fuente; la media
    post-2023 y la normalización se anotan en NOTA. Bandas grises:
    recesiones NBER.
    """
    H = fred_series("JTSHIL", refresh=refresh)
    U = fred_series("UNEMPLOY", refresh=refresh)
    V = fred_series("JTSJOL", refresh=refresh)
    res = (np.log(H) - 0.5 * np.log(U) - 0.5 * np.log(V)).dropna()
    res = 100.0 * (res - res.loc[:"2019-12-31"].mean())
    m_post = float(res.loc["2023-01-01":].mean())

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    sombrear_recesiones(ax, desde=res.index.min(), hasta=res.index.max(),
                        refresh=refresh)
    ax.axhline(0.0, color=SPINE, lw=0.8)
    ax.plot(res.index, res.values, **{**S1, "linewidth": 0.9})
    ax.axhline(m_post, xmin=0.86, color=TINTA, lw=0.9, ls=":")
    # El texto va a la zona vacía bajo −40 (encima pisaría la propia serie).
    ax.annotate(f"media 2023–hoy:\n{menos(f'{m_post:+.0f}')} puntos log",
                xy=(res.index[-1], m_post), xytext=(-4, -62),
                textcoords="offset points", color=TEXTO, ha="right",
                va="top", arrowprops={**FLECHA, "shrinkB": 3})
    # Esquina superior izquierda, por encima del arranque de la serie.
    ax.annotate("0 = media 2001–19", xy=(0.02, 0.97),
                xycoords="axes fraction", color=NOTA, ha="left", va="top")
    ax.set_ylabel("puntos log")
    ax.set_xlim(res.index.min(), res.index.max())
    ax.set_ylim(-78.0, 34.0)
    guardar(fig, "fig_eficiencia_matching.pdf")



# ranura: tercio  usos: Slides08mav.tex (marco 48, «Mini-proyecto: ¿está la IA moviendo ya el mercado laboral?») y Slides05mav.tex (marco 45, también «tercio»)
def fig_ia_event_study(refresh: bool = False) -> None:
    """30. Event study estatal de IA: LP de panel alrededor de nov. 2022.

    x_{s,t} = z(exposición IA 2019) × 1{t = nov. 2022}: los β_h de
    panel_lp (FE de estado y de mes, EE cluster por estado) son el cambio
    diferencial del desempleo desde oct. 2022 por +1 d.e. de exposición;
    h < 0 son las pre-tendencias. Es la figura del proyecto final: los
    alumnos la reconstruyen con lp.panel_lp.

    DIBUJO: ranura «media», sin título ni nota de fuente; el evento, la
    banda y las pre-tendencias en NOTA. NO cabe en «tercio» (1,75 in): la
    etiqueta del eje x se sale de la caja y el recorte se la come.
    """
    from puremacro.fetch.state_industry_panel import STATE_AI_EXPOSURE_2019
    from puremacro.lp.panel import panel_lp

    pan = panel_paro_estatal(refresh=refresh)
    pan = pan[pan["date"] >= "2021-01-01"].copy()  # fuera el rebote COVID
    expo = pd.Series(STATE_AI_EXPOSURE_2019)
    z = (expo - expo.mean()) / expo.std()
    evento = pd.Timestamp("2022-11-01")
    pan["sh"] = pan["code"].map(z) * (pan["date"] == evento).astype(float)
    ancho = pan.set_index(["code", "date"])[["urate", "sh"]].sort_index()
    # h = −1 y h = −2 se EXCLUYEN: con n_lags=2 la dependiente y_{t+h}−y_{t−1}
    # es idénticamente cero (h=−1) o combinación lineal de los rezagos de
    # control (h=−2), así que β = 0 por construcción, no por los datos.
    horizontes = list(range(-6, -2)) + list(range(0, 25))
    res = panel_lp(ancho, y="urate", x="sh", horizons=horizontes, n_lags=2)

    hs = res["h"].to_numpy()
    beta = res["beta"].to_numpy()
    lo, hi = res["lo"].to_numpy(), res["hi"].to_numpy()
    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    # Dos tramos (pre y post) para no interpolar sobre el hueco de h=−2,−1.
    for m in (hs < 0, hs >= 0):
        ax.fill_between(hs[m], lo[m], hi[m], color=BANDA, linewidth=0,
                        zorder=1)
    ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
    ax.axvline(0.0, color=SPINE, lw=0.8, ls="--", zorder=2)
    for m in (hs < 0, hs >= 0):
        ax.plot(hs[m], beta[m], marker="o", ms=2.0, zorder=3,
                **{**S1, "linewidth": 1.0})
    ax.set_ylim(-0.145, 0.18)
    # Evento en vertical, pegado a la línea discontinua por su izquierda y
    # desde abajo: el hueco h = −2, −1 no tiene banda ni puntos.
    ax.annotate("ChatGPT", xy=(0.0, -0.14), xytext=(-2, 0),
                textcoords="offset points", color=NOTA, ha="right",
                va="bottom", rotation=90)
    # El rótulo se CALCULA: la propia banda al 90% excluye el cero en parte
    # de los horizontes previos.
    pre = hs < 0
    n_fuera = int(((lo[pre] > 0.0) | (hi[pre] < 0.0)).sum())
    # Halo de tarjeta: la vertical del evento pasa por detrás de la nota.
    nota = ax.annotate(f"previos: {n_fuera} de {int(pre.sum())}\nexcluyen el 0",
                       xy=(0.03, 0.97), xycoords="axes fraction", color=NOTA,
                       ha="left", va="top")
    nota.set_path_effects(_halo(FONDO))
    ax.annotate("banda 90%", xy=(0.97, 0.03), xycoords="axes fraction",
                color=NOTA, ha="right", va="bottom")
    ax.set_xlabel("meses tras nov. 2022")
    ax.set_ylabel("Δ desempleo (pp)")
    ax.set_xticks([-6, 0, 6, 12, 18, 24])
    guardar(fig, "fig_ia_event_study.pdf")



# ===========================================================================
# Tanda 4 — "A5 + remate": datos
# ===========================================================================
TAX14_DIR = PUREMACRO_ROOT / "puremacro" / "replication" / "data"
DGLP_CSV_SRC = DATA / "dglp_2011_fiscal_consolidations.csv"
BANXICO_DIR = Path(os.environ.get("MAV_BANXICO_RAW_DIR", str(DATA)))

# Recesiones "clásicas" de México (picos/valles aproximados, no hay comité
# NBER): desaceleración post-dotcom 2000–2003 (pico ago. 2000, valle sep.
# 2003), Gran Recesión 2008Q3–2009Q2 y la recesión 2019Q3–2020Q2 que
# desemboca en el COVID. Aproximación declarada en la nota de la figura.
_REC_MEX = [("2000-08-01", "2003-09-30"),
            ("2008-07-01", "2009-06-30"),
            ("2019-07-01", "2020-06-30")]


def sombrear_recesiones_mex(ax: plt.Axes) -> None:
    """Recesiones MEX universales en #808080 con alpha=0.20 y borde #767676."""
    for ini, fin in _REC_MEX:
        ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin),
                   facecolor=RECESION_HEX, alpha=RECESION_ALPHA,
                   edgecolor=SPINE, lw=0.6, linestyle=":", zorder=0)


def _snapshot_puremacro(nombre: str, origen: Path, *,
                        refresh: bool = False) -> Path:
    """Copia un CSV de puremacro a data_curso/ (patrón de datos_gali).

    Resuelto por ruta_dato(): si el paquete congelado ya trae el snapshot, se
    usa ese y no se vuelve a copiar."""
    cache = ruta_dato(nombre)
    if not cache.exists() or refresh:
        shutil.copy(origen, cache)
        print(f"  [copiado] {cache.name} (snapshot puremacro)")
    return cache


def datos_tax14(*, refresh: bool = False) -> tuple[pd.DataFrame, float]:
    """Datos fiscales de EUA + choque narrativo Romer–Romer (notebook 14).

    Muestra común 1950Q1–2006Q4: tau/g/y = 100·log de recaudación federal
    real, gasto federal real y PIB real (snapshot tax14_us_fiscal.csv);
    rr = cambios impositivos exógenos de Romer–Romer en % del PIB (0 en
    trimestres sin ley), vía load_romer_romer_2010(csv_path=snapshot).
    Devuelve (d, SCALE): SCALE pasa un choque de 1% del PIB a % de cambio
    de la recaudación (1/(T/Y) medio).
    """
    fis_csv = _snapshot_puremacro("tax14_us_fiscal.csv",
                                  TAX14_DIR / "tax14_us_fiscal.csv",
                                  refresh=refresh)
    narr_csv = _snapshot_puremacro("tax14_narrative_tax_shocks.csv",
                                   TAX14_DIR / "tax14_narrative_tax_shocks.csv",
                                   refresh=refresh)
    from puremacro.narrative import load_romer_romer_2010
    fiscal = pd.read_csv(fis_csv)
    fiscal["date"] = pd.to_datetime(fiscal["date"])
    fiscal = fiscal.set_index("date").loc["1950-01-01":"2006-12-31"]
    rr = load_romer_romer_2010(csv_path=narr_csv)
    d = pd.DataFrame({
        "tau": 100.0 * np.log(fiscal["fedtax"] / fiscal["gdpdef"]),
        "g": 100.0 * np.log(fiscal["fedspend"] / fiscal["gdpdef"]),
        "y": 100.0 * np.log(fiscal["gdpc1"]),
        "rr": rr.quarterly.reindex(fiscal.index).fillna(0.0),
    })
    scale = float(1.0 / (fiscal["fedtax"] / fiscal["gdp"]).mean())
    if not 6.0 < scale < 12.0:
        raise RuntimeError(f"T/Y fuera de rango: SCALE = {scale:.1f}")
    return d, scale


def datos_fisher(*, refresh: bool = False) -> pd.DataFrame:
    """Sistema de Fisher (2006): [Δlog p_I, Δlog (Y/H), Δlog H per cápita].

    p_I = PIRIC (precio relativo de la inversión, ya cacheado); Y/H y H
    per cápita del snapshot gali1999.csv (OPHNFB, HOANBS/CNP16OV).
    Muestra 1948–2019 (pre-COVID).
    """
    piric = fred_series("PIRIC", refresh=refresh)
    cache = _snapshot_puremacro("gali1999.csv", GALI_CSV_SRC, refresh=refresh)
    g = pd.read_csv(cache)
    g["date"] = pd.to_datetime(g["date"])
    g = g.set_index("date").sort_index()
    df = pd.concat({
        "dpi": 100.0 * np.log(piric).diff(),
        "dprod": 100.0 * np.log(g["ophnfb"]).diff(),
        "dh": 100.0 * np.log(g["hoanbs"] / g["cnp16ov"]).diff(),
    }, axis=1).dropna()
    return df.loc["1948-01-01":"2019-12-31"]


def datos_rz(*, refresh: bool = False) -> pd.DataFrame:
    """Ramey–Zubairy (2018): snapshot rz2018.csv en unidades de multiplicador.

    y, g y news se dividen entre el PIB potencial (rgdp_pott6, la tendencia
    polinómica de grado 6 de RZ) — la transformación de Gordon–Krenn — y se
    expresan en %. cy/cg son sumas acumuladas (demediadas) de y y g: con
    ellas la variable dependiente de lp_hac, y_{t+h} − y_{t−1}, ES la suma
    Σ_{j=0..h} de la respuesta — el numerador/denominador del multiplicador
    integral. ylag/glag: controles pre-rezagados (lp_hac incluiría el
    contemporáneo si se pasan sin rezagar).
    """
    cache = _snapshot_puremacro("rz2018.csv", TAX14_DIR / "rz2018.csv",
                                refresh=refresh)
    d = pd.read_csv(cache)
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()
    pot = d["rgdp_pott6"]
    out = pd.DataFrame({
        "y": 100.0 * d["rgdp"] / pot,
        "g": 100.0 * (d["ngov"] / d["pgdp"]) / pot,
        "news": 100.0 * d["news"] / (d["pgdp"] * pot),
        "unemp": d["unemp"],
    }).dropna()
    out["cy"] = (out["y"] - out["y"].mean()).cumsum()
    out["cg"] = (out["g"] - out["g"].mean()).cumsum()
    out["ylag"] = out["y"].shift(1)
    out["glag"] = out["g"].shift(1)
    return out.dropna()


_DGLP_PAISES = ["AUS", "AUT", "BEL", "CAN", "DNK", "FIN", "FRA", "DEU",
                "IRL", "ITA", "JPN", "NLD", "PRT", "ESP", "SWE", "GBR", "USA"]


def datos_austeridad(*, refresh: bool = False) -> pd.DataFrame:
    """Panel ANUAL (code, date): PIB real y consolidaciones narrativas DGLP.

    Consolidaciones: snapshot LOCAL dglp_2011_fiscal_consolidations.csv
    (versión actualizada a 2020 del
    dataset de Devries et al. 2011 / IMF WP 24/210), cargado con
    load_dglp_2011(csv_path=..., flip_sign=False) para conservar la
    convención "consolidación = positivo"; la serie trimestral del loader
    se reagrega al año (suma = total anual en % del PIB). PIB: OCDE QNA
    (log_gdp_real, base L) para los 17 países DGLP desde 1975 (la mayoría
    publica desde 1995), promediado al año. Frecuencia ANUAL a propósito:
    es la del dataset y la de Guajardo–Leigh–Pescatori — en trimestral el
    "1%" se reparte en 0.25 por trimestre durante episodios multianuales
    y el β por unidad trimestral se infla ×4–5 (sondeado). Muestra hasta
    2019 (pre-COVID). Cachea ambos insumos en data_curso/.
    """
    DATA.mkdir(exist_ok=True)
    cache_con = DATA / "dglp_consolidaciones_trimestrales.csv"
    cache_gdp = DATA / "oecd_qna_dglp17.csv"

    if not cache_con.exists() or refresh:
        if not DGLP_CSV_SRC.exists():
            raise RuntimeError(
                f"sin snapshot local de Devries/DGLP ({DGLP_CSV_SRC}) — "
                "figura omitida; el plan preveía distribuir ese CSV aparte")
        from puremacro.narrative import load_dglp_2011
        instr = load_dglp_2011(csv_path=DGLP_CSV_SRC, flip_sign=False)
        con = pd.concat(
            [pd.DataFrame({"code": c, "date": inst.quarterly.index,
                           "x": inst.quarterly.values})
             for c, inst in sorted(instr.items())], ignore_index=True)
        con.to_csv(cache_con, index=False)
        print(f"  [derivado] {cache_con.name} ({con['code'].nunique()} países)")
    con = pd.read_csv(cache_con)
    con["date"] = pd.to_datetime(con["date"])

    if not cache_gdp.exists() or refresh:
        from puremacro.fetch.oecd_qna_expenditure import fetch_qna_expenditure
        q = fetch_qna_expenditure(_DGLP_PAISES, start_period="1975")
        q = q[q["variable"] == "log_gdp_real"]
        if q.empty:
            raise RuntimeError("OCDE QNA no devolvió PIB para el panel DGLP")
        q.to_csv(cache_gdp, index=False)
        print(f"  [descargado] {cache_gdp.name}")
    gdp = pd.read_csv(cache_gdp)
    gdp = gdp[gdp["variable"] == "log_gdp_real"].copy()
    gdp["date"] = pd.to_datetime(gdp["date"])

    partes = []
    for code in _DGLP_PAISES:
        sub = gdp[gdp["code"] == code].sort_values("date")
        if sub.empty:
            print(f"  [aviso] {code} sin PIB en la QNA — omitido del panel")
            continue
        y_q = pd.Series(100.0 * sub["value"].to_numpy(), index=sub["date"])
        y = y_q.groupby(y_q.index.year).mean()          # log-nivel anual
        x_q = con[con["code"] == code].set_index("date")["x"]
        x = (x_q.groupby(x_q.index.year).sum()          # % del PIB por año
             .reindex(y.index).fillna(0.0))
        anhos = y.index[(y.index >= 1978) & (y.index <= 2019)]
        fechas = pd.to_datetime([f"{a}-01-01" for a in anhos])
        partes.append(pd.DataFrame({"code": code, "date": fechas,
                                    "y": y.loc[anhos].values,
                                    "x": x.loc[anhos].values}))
    df = pd.concat(partes, ignore_index=True)
    if df["code"].nunique() < 12:
        raise RuntimeError(
            f"solo {df['code'].nunique()} países con PIB — panel DGLP flaco")
    return df


def serie_epu_mex(*, refresh: bool = False) -> pd.Series:
    """EPU mensual de México (Baker–Bloom–Davis) vía puremacro; cache CSV."""
    DATA.mkdir(exist_ok=True)
    cache = DATA / "epu_mex_mensual.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        return pd.Series(df["epu"].to_numpy(),
                         index=pd.to_datetime(df["date"]), name="epu")
    from puremacro.fetch import epu as epu_mod
    largo = epu_mod.fetch(refresh=refresh)
    mex = largo[largo["code"] == "MEX"].sort_values("date")
    if mex.empty:
        raise RuntimeError("el workbook EPU no trae México")
    s = pd.Series(mex["value"].to_numpy(), index=pd.to_datetime(mex["date"]),
                  name="epu")
    pd.DataFrame({"date": s.index, "epu": s.values}).to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return s


def serie_ip_mex(*, refresh: bool = False) -> pd.Series:
    """100·log de la producción industrial de México (OCDE MEI, SA).

    FRED retiró las series MEI (MEXPROINDMISMEI da 404, sondeado jul. 2026),
    así que se usa puremacro.fetch.oecd_mei (log_ip ya viene en log).
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "oecd_mei_mex_log_ip.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        return pd.Series(df["log_ip_x100"].to_numpy(),
                         index=pd.to_datetime(df["date"]), name="ip")
    from puremacro.fetch.oecd_mei import fetch as fetch_mei
    df = fetch_mei(codes=["MEX"], start_period="1993")
    sub = df[df["variable"] == "log_ip"].sort_values("date")
    if sub.empty:
        raise RuntimeError("OCDE MEI sin log_ip para MEX")
    s = pd.Series(100.0 * sub["value"].to_numpy(),
                  index=pd.to_datetime(sub["date"]), name="ip")
    pd.DataFrame({"date": s.index, "log_ip_x100": s.values}).to_csv(
        cache, index=False)
    print(f"  [guardado] {cache.name}")
    return s


def datos_banxico(*, refresh: bool = False) -> pd.DataFrame:
    """Postura narrativa mensual de Banxico desde los parquets procesados.

    ATAJO DE DATOS (sin scraping): banxico_stance_monthly.parquet trae
    banxico_direction (+1 restrictiva / −1 expansiva / 0 sin cambio, por
    anuncio) y banxico_stance_signed, que NO es una acumulación: es la SUMA
    MÓVIL DE 6 MESES de banxico_direction (verificado sobre el cache —
    ``banxico_direction.rolling(6, min_periods=1).sum()`` la reproduce con
    diferencia máxima 0.0, y por eso el índice está acotado en [−6, +6];
    con ventanas de 3 o 12 la diferencia máxima es 3.0 y 6.0). El cumsum
    de la dirección sería otro objeto: recorre [1, 26], nunca es negativo
    y correlaciona 0.10 con esta columna. Los parquets locales NO traen
    índices LTUI up/down — se usa la postura direccional, y la figura lo
    declara. Cachea CSV en data_curso/.
    """
    DATA.mkdir(exist_ok=True)
    cache = DATA / "banxico_stance_monthly.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")
    src = BANXICO_DIR / "banxico_stance_monthly.parquet"
    if not src.exists():
        raise RuntimeError(
            f"sin parquet de postura de Banxico ({src}) — figura omitida")
    df = pd.read_parquet(src)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    if not {"banxico_direction", "banxico_stance_signed"} <= set(df.columns):
        raise RuntimeError(
            "el parquet de Banxico no trae direction/stance_signed — "
            "figura omitida")
    df.reset_index().to_csv(cache, index=False)
    print(f"  [guardado] {cache.name}")
    return df


# ranura: ancha  usos: Slides05 marco 27 (sugerida "media": 1×3 paneles no caben en 2.65 in)
def fig_multiplicador_tres_vias(refresh: bool = False) -> None:
    """31. El multiplicador impositivo por tres vías (mazo A5).

    Un choque impositivo de 1% del PIB, tres identificaciones:
      (a) Blanchard–Perotti institucional VÍA cholesky_svar: el sistema se
          estima en [τ − θ·y, g, y] con θ = 2.08 (la elasticidad del
          código tributario de BP). El residuo de la primera ecuación es
          exactamente u_τ − θ·u_y = el choque fiscal ajustado por ciclo de
          BP, así que el Cholesky con esa variable primero ES la
          identificación BP (transformación lineal del VAR; verificado
          contra el notebook 14 de puremacro, que usa la matriz de impacto
          explícita). Impacto sobre τ observado = irf(τ*) + θ·irf(y).
      (b) Narrativa-LP: lp_hac del PIB sobre rr_exog (% del PIB).
      (c) Proxy-SVAR (Mertens–Ravn): rr_exog como instrumento externo del
          residuo fiscal (proxy_svar); primera etapa débil sobre la
          recaudación agregada — la F efectiva se imprime y va en la nota
          del panel.
    Dibujo: tres paneles a la anchura de la lámina ("ancha"), banda 90% y
    pico anotado en cada panel; sin título ni fuente (los lleva el marco).
    """
    from puremacro.lp.jorda import lp_hac
    from puremacro.var.identify.cholesky import cholesky_svar
    from puremacro.var.identify.proxy import proxy_svar

    d, scale = datos_tax14(refresh=refresh)
    H = 16
    hs = np.arange(H + 1)
    theta = 2.08

    # (a) BP: Cholesky sobre [tau - theta*y, g, y].
    d_bp = d.assign(tau_adj=d["tau"] - theta * d["y"])
    Y_bp = d_bp[["tau_adj", "g", "y"]].to_numpy()
    res_bp = cholesky_svar(Y_bp, p=4, horizon=H, n_boot=500, seed=0)
    imp_tau = res_bp.irf_point[0, 0, 0] + theta * res_bp.irf_point[0, 2, 0]
    if imp_tau <= 0:
        raise RuntimeError("impacto del choque BP sobre τ debe ser > 0")
    c_bp = scale / imp_tau
    m_bp = c_bp * res_bp.irf_point[:, 2, 0]
    lo_bp = c_bp * res_bp.irf_lower[:, 2, 0]
    hi_bp = c_bp * res_bp.irf_upper[:, 2, 0]

    # (b) Romer–Romer narrativa-LP (rr ya está en % del PIB).
    irf_lp = lp_hac(d, "y", "rr", horizons=range(0, H + 1), n_lags=4)

    # (c) Proxy-SVAR con rr como instrumento del residuo de τ.
    Y = d[["tau", "g", "y"]].to_numpy()
    prox = proxy_svar(Y, p=4, horizon=H, instrument_series=d["rr"].to_numpy(),
                      n_boot=500, seed=0)
    print(f"  [info] proxy-SVAR: F efectiva primera etapa = "
          f"{prox.first_stage_F:.1f}")
    c_pr = scale / prox.irf_point[0, 0, 0]
    m_pr = c_pr * prox.irf_point[:, 2, 0]
    b1 = c_pr * prox.irf_lower[:, 2, 0]
    b2 = c_pr * prox.irf_upper[:, 2, 0]
    lo_pr, hi_pr = np.minimum(b1, b2), np.maximum(b1, b2)

    pico_bp = float(m_bp[:13].min())
    pico_rr = float(irf_lp["beta"].iloc[:13].min())
    if not (-3.0 < pico_bp < 0.2 and pico_rr < pico_bp - 0.5):
        raise RuntimeError(
            f"se esperaba BP ≈ −1 y RR claramente más negativo; salió "
            f"BP {pico_bp:+.2f} y RR {pico_rr:+.2f}")

    # Tres bandas superpuestas son ilegibles en gris: small multiples 1×3
    # con eje y compartido; cada panel lleva su banda y su pico anotado.
    pico_bp_s = menos(f"{pico_bp:+.1f}")
    pico_rr_s = menos(f"{pico_rr:+.1f}")
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharey=True,
                             layout="constrained")
    paneles = (
        (axes[0], m_bp, lo_bp, hi_bp, "Blanchard–Perotti",
         f"pico {pico_bp_s}"),
        (axes[1], irf_lp["beta"].to_numpy(), irf_lp["lo"].to_numpy(),
         irf_lp["hi"].to_numpy(), "Romer–Romer + LP", f"pico {pico_rr_s}"),
        (axes[2], m_pr, lo_pr, hi_pr, "Proxy-SVAR",
         f"F = {prox.first_stage_F:.1f}: instrumento débil"),
    )
    for ax, m, lo, hi, titulo_panel, nota in paneles:
        ax.fill_between(hs, lo, hi, color=BANDA, linewidth=0, zorder=1)
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
        ax.plot(hs, m, zorder=3, **S1)
        ax.set_title(titulo_panel)
        ax.set_xticks(hs[::4])
        ax.annotate(nota, xy=(0.04, 0.04), xycoords="axes fraction",
                    color=NOTA, ha="left", va="bottom")
    axes[0].annotate("banda 90%", xy=(0.97, 0.04), xycoords="axes fraction",
                     color=NOTA, ha="right", va="bottom")
    axes[0].set_ylabel("PIB real (%)")
    axes[1].set_xlabel("Trimestres tras el choque")
    guardar(fig, "fig_multiplicador_tres_vias.pdf")



# ranura: media  usos: Slides05 marco 34
def fig_lp_vs_svar_gali(refresh: bool = False) -> None:
    """32. LP-HAC vs Cholesky-SVAR sobre los datos de Galí (mazo A5).

    Mismo sistema bivariado [Δlog productividad, log horas per cápita]
    con los MISMOS 4 rezagos. El Cholesky con la productividad primero y
    la LP de las horas sobre dprod (con 4 rezagos de ambos como controles)
    estiman en población LA MISMA IRF (Plagborg-Møller–Wolf 2021): en
    muestra coinciden en h cortos y divergen al crecer h, con bandas LP
    más anchas. IRF normalizada a una innovación unitaria de dprod.
    Dibujo: un panel a media lámina; banda SVAR sólida y banda LP rayada,
    dos series con etiqueta directa; sin título ni fuente.
    """
    from puremacro.lp.jorda import lp_hac
    from puremacro.var.identify.cholesky import cholesky_svar

    cache = _snapshot_puremacro("gali1999.csv", GALI_CSV_SRC, refresh=refresh)
    g = pd.read_csv(cache)
    g["date"] = pd.to_datetime(g["date"])
    g = g.set_index("date").sort_index().loc[:"2007-12-31"]
    df = pd.concat({
        "dprod": 100.0 * np.log(g["ophnfb"]).diff(),
        "h": 100.0 * np.log(g["hoanbs"] / g["cnp16ov"]),
    }, axis=1).dropna()
    df["h"] -= df["h"].mean()

    H = 20
    hs = np.arange(H + 1)
    res = cholesky_svar(df[["dprod", "h"]].to_numpy(), p=4, horizon=H,
                        n_boot=500, seed=0)
    unit = res.irf_point[0, 0, 0]  # 1 d.e. → innovación unitaria de dprod
    irf_sv = res.irf_point[:, 1, 0] / unit
    lo_sv = res.irf_lower[:, 1, 0] / unit
    hi_sv = res.irf_upper[:, 1, 0] / unit

    irf_lp = lp_hac(df, "h", "dprod", horizons=range(0, H + 1), n_lags=4)

    ancho_sv = float(np.mean(hi_sv[12:] - lo_sv[12:]))
    ancho_lp = float(np.mean(irf_lp["hi"].iloc[12:] - irf_lp["lo"].iloc[12:]))
    gap_corto = float(np.abs(irf_lp["beta"].iloc[:3].to_numpy()
                             - irf_sv[:3]).max())
    if not (ancho_lp > ancho_sv and gap_corto < 0.35):
        raise RuntimeError(
            f"se esperaba banda LP más ancha y coincidencia en h cortos; "
            f"salió ancho LP {ancho_lp:.2f} vs SVAR {ancho_sv:.2f}, "
            f"gap corto {gap_corto:.2f}")

    beta_lp = irf_lp["beta"].to_numpy()
    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    # Dos bandas solapadas: la del SVAR sólida y la de la LP rayada.
    ax.fill_between(hs, lo_sv, hi_sv, color=BANDA, linewidth=0, zorder=1)
    ax.fill_between(hs, irf_lp["lo"], irf_lp["hi"], facecolor="none",
                    hatch="///", edgecolor=BANDA_BORDE, linewidth=0,
                    zorder=1)
    ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
    ax.plot(hs, irf_sv, marker="o", ms=2.4, zorder=3, label="SVAR(4)", **S1)
    ax.plot(hs, beta_lp, marker="s", ms=2.2, zorder=3, label="LP-HAC", **S2)

    # Las dos sendas cruzan cualquier texto puesto sobre ellas (van en
    # pendiente): las etiquetas van al final, fuera del eje. La nota de los
    # h cortos vive bajo la línea de cero, donde no hay banda.
    ax.annotate("coinciden en h cortos", xy=(1.5, float(irf_sv[1]) - 0.05),
                xytext=(2.2, -0.13), textcoords="data", color=NOTA,
                ha="left", va="center", arrowprops=FLECHA, zorder=4)
    ax.annotate("divergen al crecer h;\nbanda LP más ancha", xy=(0.98, 0.97),
                xycoords="axes fraction", color=NOTA, ha="right", va="top",
                zorder=4).set_path_effects(_halo(FONDO))

    ax.set_xlabel("Trimestres tras la innovación")
    ax.set_ylabel("Horas per cápita (%)")
    ax.set_xticks(hs[::4])
    ax.set_xlim(-0.6, hs[-1] + 0.6)
    ax.set_ylim(-0.22, 1.2)
    ax.set_yticks([0.0, 0.4, 0.8, 1.2])
    etiquetar(ax, donde="fin")
    guardar(fig, "fig_lp_vs_svar_gali.pdf")



# ranura: dos_tercios  usos: Slides05 marco 22
def fig_fisher_fevd(refresh: bool = False) -> None:
    """33. FEVD de Fisher (2006): choque neutral vs específico a la inversión.

    bq_svar SÍ admite el sistema trivariado (firma leída: n variables,
    permanent_var_idx) y su factorización Cholesky de la covarianza de
    largo plazo Ω impone la triangularidad COMPLETA de largo plazo con el
    precio primero: solo el choque IST mueve p_I a largo plazo; IST +
    neutral mueven la productividad; el tercero es transitorio. FEVD del
    NIVEL de la productividad: irf_point ya viene acumulada (respuesta de
    nivel), así que Var del error de pronóstico = Σ_l irf_point[l]².
    Dibujo: barras apiladas a dos tercios de lámina; los tres choques se
    nombran junto al último apilado (con su participación a h = 40), sin
    leyenda, título ni fuente.
    """
    from puremacro.var.identify.bq import bq_svar

    df = datos_fisher(refresh=refresh)
    Y = df[["dpi", "dprod", "dh"]].to_numpy()
    res = bq_svar(Y, p=4, horizon=40, permanent_var_idx=0, n_boot=200, seed=0)

    cum_sq = np.cumsum(res.irf_point ** 2, axis=0)  # (H+1, n, n), niveles
    shares = cum_sq / cum_sq.sum(axis=2, keepdims=True)
    hs_sel = [1, 4, 8, 16, 24, 40]
    s_ist = np.array([shares[h, 1, 0] for h in hs_sel])
    s_neu = np.array([shares[h, 1, 1] for h in hs_sel])
    s_otr = np.array([shares[h, 1, 2] for h in hs_sel])
    if not (s_ist[-1] + s_neu[-1]) > 0.6:
        raise RuntimeError(
            "a 40 trimestres los choques tecnológicos deberían dominar la "
            f"productividad; salió {s_ist[-1] + s_neu[-1]:.2f}")

    x = np.arange(len(hs_sel))
    ancho = 0.62
    tec_lp = 100.0 * (s_ist[-1] + s_neu[-1])
    print(f"  [info] tecnología a h = 40: {tec_lp:.0f}% de la FEVD")
    # Grises escalonados + hatching distinto por segmento, separador del
    # color del fondo (el hatch sale en color de fondo sobre los grises).
    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    segmentos = (
        (100 * s_ist, np.zeros_like(s_ist), 0, "IST"),
        (100 * s_neu, 100 * s_ist, 1, "Neutral"),
        (100 * s_otr, 100 * (s_ist + s_neu), 2, "No tecnológico"),
    )
    for alto, base, k, nombre in segmentos:
        ax.bar(x, alto, ancho, bottom=base, color=BARRA_GRIS[k],
               hatch=BARRA_HATCH[k], edgecolor=FONDO, linewidth=1.0)
        # Nombre del choque junto al último apilado, a la altura de su
        # segmento, con la participación a h = 40.
        ax.annotate(f"{nombre} {alto[-1]:.0f}%",
                    xy=(x[-1] + ancho / 2, base[-1] + alto[-1] / 2),
                    xytext=(3, 0), textcoords="offset points", ha="left",
                    va="center", color=TEXTO, annotation_clip=False)

    ax.set_xticks(x, [str(h) for h in hs_sel])
    ax.set_xlabel("Horizonte h (trimestres)")
    ax.set_ylim(0, 100)
    ax.set_ylabel("FEVD de la productividad (%)")
    guardar(fig, "fig_fisher_fevd.pdf")



# ranura: dos_tercios  usos: ninguno desde el 3-nov-2026 (Slides05 usa fig_rz_regimenes)
def fig_rz_multiplicadores(refresh: bool = False) -> None:
    """34. Multiplicadores acumulados de Ramey–Zubairy (2018).

    Multiplicador integral m(h) = Σ respuesta acumulada del PIB / Σ
    respuesta acumulada del gasto, ambos como % del PIB potencial y ante
    las noticias militares (news, % del PIB potencial nominal). Tres
    especificaciones: lineal (lp_hac), umbral de holgura u > 6.5
    (lp_state_dep toma ``threshold`` en la escala CRUDA del estado, así
    que se pasa 6.5 tal cual; puremacro ≥ 3.4) y logística γ = 3
    (``threshold=None``: centrada en la media de u, como exige la firma).
    Bandas: banda HAC del numerador dividida entre el denominador puntual
    (aproximación de banda del cociente, declarada). Se grafica h ≥ 4:
    en h < 4 el denominador (gasto acumulado) es casi cero y el cociente
    no es interpretable.
    Dibujo: tres paneles a dos tercios de lámina con eje y compartido; el
    valor a 2 años va anotado en cada panel; sin título ni fuente.
    """
    from puremacro.lp.jorda import lp_hac
    from puremacro.lp.state_dep import lp_state_dep

    d = datos_rz(refresh=refresh)
    H = 16
    hs = range(0, H + 1)
    # OJO colinealidad: los rezagos de cy que lp_hac añade solos YA son los
    # rezagos de y (cy_{t-1} − cy_{t-2} = y_{t-1} − media), así que pasar
    # ylag como control adicional hace X'X singular. Numerador (cy): solo
    # glag como control; denominador (cg): solo ylag.
    ctl_y = ["glag"]
    ctl_g = ["ylag"]
    u65 = 6.5   # umbral en la escala cruda de u (%), como pide lp_state_dep
    print(f"  [info] umbral u>{u65} en escala cruda "
          f"(media u = {d['unemp'].mean():.1f})")

    ly = lp_hac(d, "cy", "news", horizons=hs, n_lags=4, controls=ctl_y)
    lg = lp_hac(d, "cg", "news", horizons=hs, n_lags=4, controls=ctl_g)
    uy = lp_state_dep(d, "cy", "news", state="unemp", horizons=hs, n_lags=4,
                      transition="threshold", threshold=u65, controls=ctl_y)
    ug = lp_state_dep(d, "cg", "news", state="unemp", horizons=hs, n_lags=4,
                      transition="threshold", threshold=u65, controls=ctl_g)
    sy = lp_state_dep(d, "cy", "news", state="unemp", horizons=hs, n_lags=4,
                      transition="logistic", gamma=3.0, controls=ctl_y)
    sg = lp_state_dep(d, "cg", "news", state="unemp", horizons=hs, n_lags=4,
                      transition="logistic", gamma=3.0, controls=ctl_g)

    h0 = 4  # denominador ≈ 0 antes de h=4
    sel = slice(h0, H + 1)
    hgrid = np.arange(H + 1)[sel]
    den_lin = lg["beta"].to_numpy()[sel]
    den_u = ug["beta_H"].to_numpy()[sel]
    den_s = sg["beta_H"].to_numpy()[sel]
    if not (den_lin > 0).all():
        raise RuntimeError("el gasto acumulado debe responder + a las "
                           "noticias militares en h≥4")
    m_lin = ly["beta"].to_numpy()[sel] / den_lin
    m_u = uy["beta_H"].to_numpy()[sel] / den_u
    m_s = sy["beta_H"].to_numpy()[sel] / den_s
    lo_lin = ly["lo"].to_numpy()[sel] / den_lin
    hi_lin = ly["hi"].to_numpy()[sel] / den_lin
    lo_u = uy["lo_H"].to_numpy()[sel] / den_u
    hi_u = uy["hi_H"].to_numpy()[sel] / den_u
    lo_s = sy["lo_H"].to_numpy()[sel] / den_s
    hi_s = sy["hi_H"].to_numpy()[sel] / den_s

    k8 = int(np.flatnonzero(hgrid == 8)[0])
    m2 = float(m_lin[k8])
    print(f"  [info] multiplicador integral lineal a 2 años: {m2:+.2f}; "
          f"umbral u>6.5: {float(m_u[k8]):+.2f}; "
          f"logística: {float(m_s[k8]):+.2f}")
    if not -1.0 < m2 < 3.0:
        raise RuntimeError(f"multiplicador lineal fuera de rango: {m2:+.2f}")

    # Tres bandas superpuestas y tres líneas casi encimadas son ilegibles
    # en gris: small multiples 1×3 con eje y compartido; el valor a 2 años
    # va anotado en cada panel y la casi identidad de los tres paneles ES
    # el mensaje ("ni con holgura").
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["dos_tercios"], sharey=True,
                             layout="constrained")
    # Los tres títulos van a dos renglones (el nombre arriba, el parámetro
    # abajo) para que compartan línea base; "Lineal" lleva el segundo vacío.
    paneles = (
        (axes[0], m_lin, lo_lin, hi_lin, "Lineal\n ", m2),
        (axes[1], m_u, lo_u, hi_u, "Umbral\nu > 6.5", float(m_u[k8])),
        (axes[2], m_s, lo_s, hi_s, "Logística\nγ = 3", float(m_s[k8])),
    )
    for ax, m, lo, hi, titulo_panel, m2_panel in paneles:
        ax.fill_between(hgrid, lo, hi, color=BANDA, linewidth=0, zorder=1)
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
        ax.axhline(1.0, color=SPINE, lw=0.8, ls=":", zorder=2)
        ax.plot(hgrid, m, zorder=3, **S1)
        ax.set_title(titulo_panel)
        ax.set_xticks(hgrid[::4])
        ax.annotate(f"2 años: {menos(f'{m2_panel:.2f}')}", xy=(0.04, 0.04),
                    xycoords="axes fraction", color=NOTA, ha="left",
                    va="bottom")
    axes[0].annotate("m = 1", xy=(hgrid[-1], 1.0), xytext=(0, -2),
                     textcoords="offset points", color=NOTA, ha="right",
                     va="top")
    axes[0].set_ylabel("Multiplicador acumulado")
    axes[1].set_xlabel("Horizonte de integración h (trimestres)")
    guardar(fig, "fig_rz_multiplicadores.pdf")


# ranura: ancha  usos: Slides05 (multiplicadores por régimen)
_RZ_UMBRAL = 6.5
_RZ_CTL = [f"{v}_l{k}" for k in range(1, 5) for v in ("y", "g", "news")]
_RZ_GUERRA = ("1941-07-01", "1945-12-31")


def datos_rz_paper(*, refresh: bool = False) -> pd.DataFrame:
    """rz2018.csv con la especificación base de Ramey–Zubairy (2018).

    y, g: PIB real y gasto real entre el potencial (Gordon–Krenn, en
    fracción); news: noticias militares entre el potencial nominal de t-1;
    u1: desempleo en t-1 (el estado está predeterminado); cy, cg: sumas
    corridas, de modo que cy(t+h) - cy(t-1) = Σ_{j=0..h} y(t+j).
    """
    cache = _snapshot_puremacro("rz2018.csv", TAX14_DIR / "rz2018.csv", refresh=refresh)
    d = pd.read_csv(cache, parse_dates=["date"]).set_index("date").sort_index()
    pot = d["rgdp_pott6"]
    out = pd.DataFrame({
        "y": d["rgdp"] / pot,
        "g": (d["ngov"] / d["pgdp"]) / pot,
        "news": d["news"] / (pot.shift(1) * d["pgdp"].shift(1)),
        "u1": d["unemp"].shift(1),
    }).dropna(subset=["y", "g", "news"])
    for k in range(1, 5):
        for v in ("y", "g", "news"):
            out[f"{v}_l{k}"] = out[v].shift(k)
    out["cy"], out["cg"] = out["y"].cumsum(), out["g"].cumsum()
    return out


def _rz_hac(X, e, L):
    XtXi = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    return XtXi @ S @ XtXi


def _rz_regimen(t: pd.DataFrame, h: int, rejilla: np.ndarray) -> tuple:
    """2SLS de un paso dentro del régimen, F efectivo HAC y conjunto AR HAC 90 %."""
    W = np.column_stack([np.ones(len(t))] + [t[c].to_numpy() for c in _RZ_CTL])
    X1 = np.column_stack([t["news"].to_numpy(), W])
    ols = lambda v: np.linalg.lstsq(X1, v, rcond=None)[0]
    b1 = ols(t["wg"].to_numpy())
    F = b1[0] ** 2 / _rz_hac(X1, t["wg"].to_numpy() - X1 @ b1, h + 1)[0, 0]
    m = ols(t["wy"].to_numpy())[0] / b1[0]
    ok = []
    for b0 in rejilla:
        w = t["wy"].to_numpy() - b0 * t["wg"].to_numpy()
        bb = ols(w)
        ok.append(bb[0] ** 2 / _rz_hac(X1, w - X1 @ bb, h + 1)[0, 0] <= 2.7055)
    ok = np.flatnonzero(ok)
    lo = rejilla[ok[0]] if ok.size else np.nan
    hi = rejilla[ok[-1]] if ok.size else np.nan
    return m, F, lo, hi


def fig_rz_regimenes(refresh: bool = False) -> None:
    """34b. Ramey–Zubairy por régimen: holgura contra sin holgura, con y sin la 2GM.

    LP-IV de un paso con la especificación de RZ (noticias / potencial nominal
    rezagado; estado = desempleo en t-1 >= 6.5; 4 rezagos de y, g y noticias),
    una regresión por régimen = constante y controles interactuados con el
    estado. Bandas Anderson–Rubin HAC al 90 %; círculo hueco donde el F
    efectivo de la primera etapa es < 10. Sustituye a fig_rz_multiplicadores
    (que mostraba un solo régimen y bandas sin la incertidumbre del
    denominador). Cifras de control a h = 8: completa 0.62 / 0.59 (F 270 / 8.2);
    sin 1941T3–1945T4: 1.07 / 0.49 (F 43 / 7.0). Origen y verificación:
    reviews/2026-11-03-slides05-revision/.
    """
    d = datos_rz_paper(refresh=refresh)
    rejilla = np.linspace(-1.5, 3.5, 1001)
    H0, H, YLO, YHI = 4, 16, -0.1, 2.2
    guerra = (d.index >= _RZ_GUERRA[0]) & (d.index <= _RZ_GUERRA[1])

    def trayectorias(sin_guerra: bool) -> dict:
        res = {"H": [], "L": []}
        for h in range(H0, H + 1):
            w = d.copy()
            w["wy"] = d["cy"].shift(-h) - d["cy"].shift(1)
            w["wg"] = d["cg"].shift(-h) - d["cg"].shift(1)
            keep = w[["wy", "wg", "news", "u1"] + _RZ_CTL].notna().all(axis=1)
            if sin_guerra:
                keep &= ~guerra
            w = w[keep]
            for reg, m in (("H", w["u1"] >= _RZ_UMBRAL), ("L", w["u1"] < _RZ_UMBRAL)):
                res[reg].append((h,) + _rz_regimen(w[m], h, rejilla))
        return {k: np.array(v) for k, v in res.items()}

    paneles = ((trayectorias(False), "Muestra completa, 1890–2015", {"H": 5.2, "L": 12.5}),
               (trayectorias(True), "Sin la Segunda Guerra Mundial", {"H": 12.5, "L": 10.0}))
    k8 = 8 - H0
    print(f"  [info] h=8: completa {paneles[0][0]['H'][k8,1]:+.2f}/{paneles[0][0]['L'][k8,1]:+.2f}; "
          f"sin 2GM {paneles[1][0]['H'][k8,1]:+.2f}/{paneles[1][0]['L'][k8,1]:+.2f}")

    fig, axes = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharey=True, layout="constrained")
    for ax, (tr, titulo, pos) in zip(axes, paneles):
        lineas = {}
        for reg, sty, nombre in (("H", S1, "holgura"), ("L", S2, "sin holgura")):
            a = tr[reg]
            h, m, F = a[:, 0], a[:, 1], a[:, 2]
            lo, hi = np.clip(a[:, 3], YLO, YHI), np.clip(a[:, 4], YLO, YHI)
            if reg == "H":
                ax.fill_between(h, lo, hi, color=BANDA, linewidth=0, zorder=1)
            else:
                for borde in (lo, hi):
                    ax.plot(h, borde, color=sty["color"], lw=0.6, ls=":", zorder=2)
            lineas[reg], = ax.plot(h, m, zorder=3, label=nombre, **sty)
            debil = F < 10
            ax.plot(h[debil], m[debil], ls="none", marker="o", ms=3.2, mfc="white",
                    mec=sty["color"], mew=0.8, zorder=4)
        ax.axhline(1.0, color=SPINE, lw=0.8, ls=":", zorder=0)
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=0)
        ax.set_title(titulo)
        ax.set_xticks([4, 8, 12, 16])
        ax.set_xlim(H0 - 0.3, H + 0.3)
        ax.set_ylim(YLO, YHI)
        ax.set_xlabel("Horizonte h (trimestres)")
        for reg in ("H", "L"):
            etiquetar(ax, artistas=[lineas[reg]], donde=pos[reg])
    axes[0].set_ylabel("Multiplicador acumulado")
    guardar(fig, "fig_rz_regimenes.pdf")



# ranura: dos_tercios  usos: Slides05 marco 43 (sugerida "media": dos paneles y 16 países no caben en 2.65 in)
def fig_austeridad_panel_lp(refresh: bool = False) -> None:
    """35. LP de panel: PIB ante consolidaciones narrativas (Devries/DGLP).

    Panel ANUAL (ver datos_austeridad). Izquierda: panel_lp_dk (FE dos
    vías + errores Driscoll–Kraay) del PIB (100·log) ante una
    consolidación de 1% del PIB. Derecha: forest plot país a país
    (lp_hac por país en h = 2 años) con el estimador de panel como
    referencia. Snapshot local del dataset (actualizado a 2020, IMF WP
    24/210): sin él la figura se omite (RuntimeError declarado). Los
    países con menos de 5 años de consolidación quedan fuera del forest
    plot (se imprimen en consola; el panel de la izquierda sí los usa).
    Dibujo: dos paneles a dos tercios de lámina; sin título ni fuente.
    """
    from puremacro.lp.jorda import lp_hac
    from puremacro.lp.panel_dk import panel_lp_dk

    pan = datos_austeridad(refresh=refresh)
    ancho = pan.set_index(["code", "date"])[["y", "x"]].sort_index()
    res = panel_lp_dk(ancho, y="y", x="x", horizons=range(0, 6), n_lags=2)
    beta2 = float(res.loc[res["h"] == 2, "beta"].iloc[0])
    if not -4.0 < beta2 < 0.4:
        raise RuntimeError(
            f"β a 2 años fuera del rango GLP plausible: {beta2:+.2f}")

    filas = []
    excluidos = []          # países fuera del forest plot (se declara en consola)
    for code in sorted(pan["code"].unique()):
        sub = pan[pan["code"] == code].set_index("date")[["y", "x"]]
        if (sub["x"] != 0).sum() < 5:
            excluidos.append(code)
            print(f"  [aviso] {code} con <5 años de consolidación — "
                  "fuera del forest plot")
            continue
        irf = lp_hac(sub, "y", "x", horizons=[2], n_lags=2)
        filas.append({"code": code, "beta": float(irf["beta"].iloc[0]),
                      "lo": float(irf["lo"].iloc[0]),
                      "hi": float(irf["hi"].iloc[0])})
    forest = (pd.DataFrame(filas).sort_values("beta")
              .reset_index(drop=True))
    _n_pan = int(pan["code"].nunique())
    print(f"  [info] panel de {_n_pan} países; forest plot con "
          f"{len(forest)}" + (f" (fuera: {', '.join(excluidos)})"
                              if excluidos else ""))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=LAMINA["dos_tercios"], layout="constrained",
        gridspec_kw={"width_ratios": [1.0, 1.1]})

    hs = res["h"].to_numpy()
    ax1.fill_between(hs, res["lo"], res["hi"], color=BANDA, linewidth=0,
                     zorder=1)
    ax1.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
    ax1.plot(hs, res["beta"], marker="o", ms=2.6, zorder=3, **S1)
    ax1.annotate(f"2 años: {menos(f'{beta2:+.2f}')}%", xy=(2, beta2),
                 xytext=(10, -20), textcoords="offset points", color=NOTA,
                 ha="center", va="top", arrowprops=FLECHA)
    ax1.annotate("banda 90%", xy=(0.04, 0.96), xycoords="axes fraction",
                 color=NOTA, ha="left", va="top")
    ax1.set_title("Panel: Driscoll–Kraay")
    ax1.set_xlabel("Años tras la consolidación")
    ax1.set_ylabel("PIB real (%)")
    ax1.set_xticks(hs)

    # Forest plot: marcador en tinta, bigotes en NOTA; la referencia del
    # panel en discontinua de tinta (la línea de 0 es la del eje, fina).
    ypos = np.arange(len(forest))
    ax2.axvline(0.0, color=SPINE, lw=0.8)
    ax2.axvline(beta2, color=TINTA, lw=1.0, ls=(0, (5, 2.2)))
    ax2.errorbar(forest["beta"], ypos,
                 xerr=[forest["beta"] - forest["lo"],
                       forest["hi"] - forest["beta"]],
                 fmt="o", ms=2.8, ls="none", color=TINTA, ecolor=NOTA,
                 elinewidth=0.9, capsize=1.5)
    ax2.annotate("panel", xy=(beta2, len(forest) - 0.6), xytext=(-3, 0),
                 textcoords="offset points", color=NOTA, ha="right",
                 va="center")
    ax2.set_yticks(ypos, forest["code"], fontsize=6.5)
    ax2.set_ylim(-0.7, len(forest) - 0.3)
    ax2.set_title("País a país, h = 2")
    ax2.set_xticks([-8, -4, 0, 4, 8])
    ax2.set_xlabel("β a 2 años (%)")
    guardar(fig, "fig_austeridad_panel_lp.pdf")



# ranura: dos_tercios  usos: Slides05 marco 47
def fig_epu_mex_irf(refresh: bool = False) -> None:
    """36. IP de México ante un choque de EPU de México, dos ordenamientos.

    VAR(12) mensual [EPU_MEX (z), 100·log IP], Cholesky con la
    incertidumbre PRIMERO (a la Bloom) y con la incertidumbre AL FINAL.
    El EPU de Baker–Bloom–Davis SÍ trae México (desde 1996; verificado en
    puremacro.fetch.epu). Muestra 1996–2019 (pre-COVID; el EPU MEX
    termina en 2023 y el COVID rompe el VAR mensual).
    Dibujo: dos paneles a dos tercios de lámina con eje y compartido; sin
    título ni fuente.
    """
    from puremacro.var.identify.cholesky import cholesky_svar

    epu = serie_epu_mex(refresh=refresh)
    ip = serie_ip_mex(refresh=refresh)
    d = pd.concat({"epu": epu, "ip": ip}, axis=1).dropna()
    d = d.loc["1996-01-01":"2019-12-31"]
    z = (d["epu"] - d["epu"].mean()) / d["epu"].std()
    Y = np.column_stack([z.to_numpy(), d["ip"].to_numpy()])

    H = 36
    hs = np.arange(H + 1)
    r1 = cholesky_svar(Y, p=12, horizon=H, n_boot=500, seed=0)
    r2 = cholesky_svar(Y, p=12, horizon=H, ordering=[1, 0], n_boot=500,
                       seed=0)
    if not float(r1.irf_point[:13, 1, 0].min()) < 0:
        raise RuntimeError("con EPU primero la IP debería caer a la Bloom")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["dos_tercios"],
                                   sharey=True, layout="constrained")
    for ax, r, titulo in ((ax1, r1, "EPU primero"),
                          (ax2, r2, "EPU al final")):
        irf = r.irf_point[:, 1, 0]
        ax.fill_between(hs, r.irf_lower[:, 1, 0], r.irf_upper[:, 1, 0],
                        color=BANDA, linewidth=0, zorder=1)
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
        ax.plot(hs, irf, zorder=3, **S1)
        ax.set_title(titulo)
        ax.set_xlabel("Meses tras el choque")
        ax.set_xticks(hs[::12])
    ax1.set_ylabel("IP de México (%)")
    ax1.annotate("banda 90%", xy=(0.96, 0.04), xycoords="axes fraction",
                 color=NOTA, ha="right", va="bottom")
    # Resultado empírico (sondeado): aquí el orden importa poco — el
    # impacto se anula por construcción pero la caída de mediano plazo
    # sobrevive casi igual. La anotación lo dice tal cual.
    ax2.annotate("impacto = 0 por\nconstrucción;\nla caída sobrevive",
                 xy=(0.96, 0.90), xycoords="axes fraction", color=NOTA,
                 ha="right", va="top")
    guardar(fig, "fig_epu_mex_irf.pdf")


# ---------------------------------------------------------------------------
# Complementos de reestructuración de Slides05 (secciones 1 a 2)
# ---------------------------------------------------------------------------
_PAISES_OCDE_GALI = [
    "MEX", "CAN", "GBR", "DEU", "FRA", "ITA",
    "ESP", "NLD", "AUT", "SWE", "DNK", "NOR",
]


def _bq_con_ic(Y: np.ndarray, *, p: int, horizon: int, cumulate,
               n_boot: int = 300, ci: float = 0.68):
    """Envoltorio compacto de bq_svar para comparaciones multi-país."""
    from puremacro.var.identify.bq import bq_svar
    return bq_svar(Y, p=p, horizon=horizon, permanent_var_idx=0,
                   cumulate=cumulate, n_boot=n_boot, ci=ci, seed=0)


def _cargar_oecd_gali_fisher(*, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Series trimestrales <=2019Q4 para Galí (1999) y Fisher (2006) por país."""
    gasto = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    lab = pd.read_csv(DATA / "qna_mercado_laboral.csv", parse_dates=["date"])
    pop = pd.read_csv(DATA / "t01_blocks/q_oecd_pop.csv.gz",
                      compression="gzip", parse_dates=["date"])
    pop_w = pop.pivot(index=["code", "date"], columns="variable",
                      values="value").reset_index()
    m = (gasto.merge(lab, on=["code", "date"], suffixes=("", "_lab"))
         .merge(pop_w, on=["code", "date"], how="left"))
    m = m[m["date"] <= "2019-12-31"].sort_values(["code", "date"])

    panel: dict[str, pd.DataFrame] = {}
    cache_gali = _snapshot_puremacro("gali1999.csv", GALI_CSV_SRC, refresh=refresh)
    g = pd.read_csv(cache_gali, parse_dates=["date"]).set_index("date").sort_index()
    peric = fred_series("PERIC", refresh=refresh)
    us = pd.DataFrame({
        "dprod": 100.0 * np.log(g["ophnfb"]).diff(),
        "dh": 100.0 * np.log(g["hoanbs"] / g["cnp16ov"]).diff(),
        "hl": 100.0 * np.log(g["hoanbs"] / g["cnp16ov"]),
        "dpi": 100.0 * np.log(peric).diff(),
    }).loc["1948-01-01":"2019-12-31"]
    us["hl"] = us["hl"] - us["hl"].mean()
    panel["USA"] = us

    for cc in _PAISES_OCDE_GALI:
        sub = m[m["code"] == cc].set_index("date").sort_index().asfreq("QS")
        if sub[["gdp", "gdp_defl", "hours", "pop"]].dropna().shape[0] < 40:
            continue
        horas_pc = 100.0 * np.log(sub["hours"] / sub["pop"])
        pib_real = 100.0 * sub["gdp"] / sub["gdp_defl"]
        df = pd.DataFrame({
            "dprod": 100.0 * np.log(pib_real / sub["hours"]).diff(),
            "dh": horas_pc.diff(),
            "hl": horas_pc,
            "dpi": (100.0 * np.log(sub["inv_equip_defl"] / sub["cons_hh_defl"]).diff()
                    if {"inv_equip_defl", "cons_hh_defl"}.issubset(sub.columns) else np.nan),
        })
        df["hl"] = df["hl"] - df["hl"].mean()
        panel[cc] = df
    return panel


def _graficar_forest_comparado(ax, filas: list[dict], *, cero_v: float = 0.0,
                               xlim: tuple[float, float] | None = None,
                               xlabel: str = "") -> None:
    """Traza comparación en diferencias (●) vs niveles (□) sobre un eje horizontal."""
    ypos = np.arange(len(filas))
    for i in ypos:
        if i % 2 == 1:
            ax.axhspan(i - 0.45, i + 0.45, color=REJILLA, alpha=0.28, lw=0, zorder=0)
    ax.axvline(cero_v, color=SPINE, lw=0.85, zorder=1)
    for y, row in zip(ypos, filas):
        # Diferencias: círculo negro sólido
        ax.plot([row["d_lo"], row["d_hi"]], [y + 0.14, y + 0.14],
                color=TINTA, lw=1.2, ls="-", zorder=2)
        ax.plot(row["d_pt"], y + 0.14, "o", ms=3.4, color=TINTA, zorder=3)
        # Niveles: cuadrado hueco gris
        ax.plot([row["l_lo"], row["l_hi"]], [y - 0.14, y - 0.14],
                color=NOTA, lw=0.95, ls="--", zorder=2)
        ax.plot(row["l_pt"], y - 0.14, "s", ms=3.2, mfc=FONDO, mec=NOTA,
                mew=0.9, zorder=3)
    ax.set_yticks(ypos, [r["label"] for r in filas], fontsize=6.6)
    ax.set_ylim(-0.6, len(filas) - 0.4)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if xlabel:
        ax.set_xlabel(xlabel)


# ranura: ancha  usos: Slides05 rotacion BQ
def fig_rotacion_bq(refresh: bool = False) -> None:
    """38. Geometría de Blanchard–Quah (1989): rotación ortogonal P -> B y Θ(1).

    VAR(3) en [Δx_t, ΔH_t] de EUA (1948–2019, pre-COVID). Panel A: residuos
    u_t, elipse Σ y rotación ψ = -35.0° de Cholesky P a BQ B. Panel B:
    acumulado de largo plazo Θ(1) = Ψ(1)B que impone Θ(1)_{12} = 0.
    """
    from puremacro.var import fit_var
    from puremacro.var.identify.bq import bq_svar
    from puremacro.var.identify.cholesky import cholesky_factor

    cache = _snapshot_puremacro("gali1999.csv", GALI_CSV_SRC, refresh=refresh)
    g = pd.read_csv(cache, parse_dates=["date"]).set_index("date").sort_index()
    Y = pd.DataFrame({
        "dx": 100.0 * np.log(g["ophnfb"]).diff(),
        "dH": 100.0 * np.log(g["hoanbs"]).diff(),
    }).loc[:"2019-12-31"].dropna().to_numpy()

    res = fit_var(Y, p=3)
    P = cholesky_factor(res.Sigma)
    bq = bq_svar(Y, p=3, horizon=20, permanent_var_idx=0, cumulate=True, n_boot=0)
    B = np.asarray(bq.irf_point[0], dtype=float)
    Psi1 = np.linalg.inv(np.eye(2) - sum(res.A_list))
    Th_chol = Psi1 @ P
    Th_bq = Psi1 @ B
    if Th_bq[0, 0] < 0:
        B[:, 0] *= -1
        Th_bq[:, 0] *= -1
    if Th_bq[1, 1] < 0:
        B[:, 1] *= -1
        Th_bq[:, 1] *= -1

    Q = np.linalg.inv(P) @ B
    psi_deg = float(np.degrees(np.arctan2(Q[1, 0], Q[0, 0])))
    theta = np.linspace(0, 2 * np.pi, 240)
    circ = np.vstack([np.cos(theta), np.sin(theta)])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: corto plazo u_t, Cholesky P vs BQ B
    e1 = P @ circ
    e2 = 2.0 * (P @ circ)
    U = res.resid
    ax1.scatter(U[:, 0], U[:, 1], s=5, color=REJILLA, alpha=0.65, lw=0, zorder=1)
    ax1.plot(e1[0], e1[1], color=NOTA, lw=0.8, ls="--", zorder=2)
    ax1.plot(e2[0], e2[1], color=REJILLA, lw=0.7, ls=":", zorder=2)
    ax1.axhline(0.0, color=SPINE, lw=0.6, zorder=1)
    ax1.axvline(0.0, color=SPINE, lw=0.6, zorder=1)

    kw_p = dict(angles="xy", scale_units="xy", scale=1, width=0.008, color=NOTA, zorder=4)
    kw_b = dict(angles="xy", scale_units="xy", scale=1, width=0.011, color=TINTA, zorder=5)
    ax1.quiver([0, 0], [0, 0], P[0, :], P[1, :], **kw_p)
    ax1.quiver([0, 0], [0, 0], B[0, :], B[1, :], **kw_b)

    ax1.annotate(r"$P_{\cdot 1}$", xy=(P[0, 0], P[1, 0]), xytext=(4, 2),
                 textcoords="offset points", color=NOTA, fontsize=7.0)
    ax1.annotate(r"$P_{\cdot 2}$ ($P_{12}{=}0$)", xy=(P[0, 1], P[1, 1]),
                 xytext=(-3, 3), textcoords="offset points", color=NOTA, ha="right", fontsize=6.8)
    ax1.annotate(r"$B_{\cdot 1}$ ($h(0){<}0$)", xy=(B[0, 0], B[1, 0]),
                 xytext=(7, -3), textcoords="offset points", color=TINTA,
                 fontweight="bold", fontsize=7.0, path_effects=_halo(FONDO))
    ax1.annotate(r"$B_{\cdot 2}$", xy=(B[0, 1], B[1, 1]), xytext=(4, 2),
                 textcoords="offset points", color=TINTA, fontweight="bold",
                 fontsize=7.0, path_effects=_halo(FONDO))

    # Arco de rotación de P_{·1} a B_{·1}
    a0 = np.arctan2(P[1, 0], P[0, 0])
    a1 = np.arctan2(B[1, 0], B[0, 0])
    arc = np.linspace(a0, a1, 40)
    rad = 0.45
    ax1.plot(rad * np.cos(arc), rad * np.sin(arc), color=TINTA, lw=0.9, zorder=5)
    ax1.annotate(f"$\\psi={psi_deg:.1f}^\\circ$".replace(".", ","),
                 xy=(rad * np.cos(0.5 * (a0 + a1)), rad * np.sin(0.5 * (a0 + a1))),
                 xytext=(0.45, -0.95), color=TINTA, fontsize=6.8,
                 path_effects=_halo(FONDO),
                 arrowprops={**FLECHA, "color": TINTA, "lw": 0.7})
    ax1.set_xlim(-1.45, 1.75)
    ax1.set_ylim(-1.35, 1.35)
    ax1.set_aspect("equal", "box")
    ax1.set_title("A. Impacto: $P$ (Cholesky) vs $B=PQ$")
    ax1.set_xlabel(r"$u_{1t}$ ($\Delta x_t$)")
    ax1.set_ylabel(r"$u_{2t}$ ($\Delta H_t$)")

    # Panel B: largo plazo Theta(1)
    elr = Psi1 @ P @ circ
    ax2.plot(elr[0], elr[1], color=NOTA, lw=0.8, ls="--", zorder=2)
    ax2.axhline(0.0, color=SPINE, lw=0.6, zorder=1)
    ax2.axvline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax2.quiver([0, 0], [0, 0], Th_chol[0, :], Th_chol[1, :], **kw_p)
    ax2.quiver([0, 0], [0, 0], Th_bq[0, :], Th_bq[1, :], **kw_b)
    ax2.annotate(r"$\widetilde{\Theta}_{\cdot 1}$", xy=(Th_chol[0, 0], Th_chol[1, 0]),
                 xytext=(3, 3), textcoords="offset points", color=NOTA,
                 fontsize=7.0, path_effects=_halo(FONDO))
    ax2.annotate(r"$\widetilde{\Theta}_{\cdot 2}$ ($\ne 0$)", xy=(Th_chol[0, 1], Th_chol[1, 1]),
                 xytext=(-5, 3), textcoords="offset points", color=NOTA,
                 ha="right", fontsize=6.8, path_effects=_halo(FONDO))
    ax2.annotate(r"$\Theta_{\cdot 1}$ (tec.)", xy=(Th_bq[0, 0], Th_bq[1, 0]),
                 xytext=(3, -8), textcoords="offset points", color=TINTA,
                 fontweight="bold", fontsize=7.0, path_effects=_halo(FONDO))
    ax2.annotate(r"$\Theta_{\cdot 2}$ ($\Theta_{12}{=}0$)", xy=(Th_bq[0, 1], Th_bq[1, 1]),
                 xytext=(5, -2), textcoords="offset points", color=TINTA,
                 fontweight="bold", fontsize=7.0, path_effects=_halo(FONDO))
    ax2.set_xlim(-1.45, 1.55)
    ax2.set_ylim(-1.25, 1.90)
    ax2.set_aspect("equal", "box")
    ax2.set_title(r"B. Largo plazo: $\Theta(1)=\Psi(1)B$")
    ax2.set_xlabel(r"Nivel LP $\Delta x$ ($\times 1$)")
    ax2.set_ylabel(r"Nivel LP $\Delta H$")
    guardar(fig, "fig_rotacion_bq.pdf")


# ranura: ancha  usos: Slides05 Gali internacional
def fig_gali_paises(refresh: bool = False) -> None:
    """39. Galí (1999) vs CEV (2003) entre países (OCDE QNA + EUA, <=2019Q4).

    Impacto sobre horas (h=0) ante +1 d.e. tecnológico con Δh_t (●) vs h_t
    en niveles per cápita (□) e IC bootstrap 68% (VAR(4)).
    """
    datos = _cargar_oecd_gali_fisher(refresh=refresh)
    filas = []
    for cc, df in datos.items():
        Yd = df[["dprod", "dh"]].dropna().to_numpy()
        Yl = df[["dprod", "hl"]].dropna().to_numpy()
        if len(Yd) < 40 or len(Yl) < 40:
            continue
        bd = _bq_con_ic(Yd, p=4, horizon=8, cumulate=True)
        bl = _bq_con_ic(Yl, p=4, horizon=8, cumulate=[True, False])
        filas.append({
            "code": cc, "label": cc,
            "d_pt": float(bd.irf_point[0, 1, 0]),
            "d_lo": float(bd.irf_lower[0, 1, 0]),
            "d_hi": float(bd.irf_upper[0, 1, 0]),
            "l_pt": float(bl.irf_point[0, 1, 0]),
            "l_lo": float(bl.irf_lower[0, 1, 0]),
            "l_hi": float(bl.irf_upper[0, 1, 0]),
        })
    filas.sort(key=lambda r: r["d_pt"])

    fig, ax = plt.subplots(figsize=LAMINA["ancha"], layout="constrained")
    _graficar_forest_comparado(
        ax, filas, xlim=(-1.15, 1.15),
        xlabel=r"Impacto en horas ($h=0$, %) ante choque tecnológico; IC 68%"
    )
    ax.plot([], [], "o-", color=TINTA, ms=3.4, lw=1.2, label=r"Diferencias ($\Delta h_t$)")
    ax.plot([], [], "s--", color=NOTA, ms=3.2, mfc=FONDO, mec=NOTA, lw=0.95,
            label=r"Niveles ($h_t$ p.c.)")
    ax.legend(loc="lower right", frameon=True, facecolor=FONDO, edgecolor=REJILLA,
              fontsize=6.8)
    guardar(fig, "fig_gali_paises.pdf")


# ranura: ancha  usos: Slides05 Fisher internacional
def fig_fisher_paises(refresh: bool = False) -> None:
    """40. Fisher (2006) entre países (OCDE QNA + EUA, <=2019Q4, VAR(4)).

    Panel A: horas a h=4 ante choque específico a inversión (+V, caída LP p_I/p_C).
    Panel B: horas a h=0 ante choque neutral (+Neutro), en Δh_t (●) vs h_t (□).
    """
    datos = _cargar_oecd_gali_fisher(refresh=refresh)
    filas_v, filas_n = [], []
    for cc, df in datos.items():
        sd = df[["dpi", "dprod", "dh"]].dropna().to_numpy()
        sl = df[["dpi", "dprod", "hl"]].dropna().to_numpy()
        if len(sd) < 40 or len(sl) < 40:
            continue
        bd = _bq_con_ic(sd, p=4, horizon=16, cumulate=True)
        bl = _bq_con_ic(sl, p=4, horizon=16, cumulate=[True, True, False])
        sv_d = -1.0 if bd.irf_point[-1, 0, 0] > 0 else 1.0
        sv_l = -1.0 if bl.irf_point[-1, 0, 0] > 0 else 1.0
        sn_d = 1.0 if bd.irf_point[-1, 1, 1] > 0 else -1.0
        sn_l = 1.0 if bl.irf_point[-1, 1, 1] > 0 else -1.0

        def _rng(b, h, j, s):
            a, c = s * float(b.irf_lower[h, 2, j]), s * float(b.irf_upper[h, 2, j])
            return float(s * b.irf_point[h, 2, j]), min(a, c), max(a, c)

        vd, vd_lo, vd_hi = _rng(bd, 4, 0, sv_d)
        vl, vl_lo, vl_hi = _rng(bl, 4, 0, sv_l)
        nd, nd_lo, nd_hi = _rng(bd, 0, 1, sn_d)
        nl, nl_lo, nl_hi = _rng(bl, 0, 1, sn_l)
        lbl = f"{cc}"
        filas_v.append({"code": cc, "label": lbl, "d_pt": vd, "d_lo": vd_lo,
                        "d_hi": vd_hi, "l_pt": vl, "l_lo": vl_lo, "l_hi": vl_hi})
        filas_n.append({"code": cc, "label": lbl, "d_pt": nd, "d_lo": nd_lo,
                        "d_hi": nd_hi, "l_pt": nl, "l_lo": nl_lo, "l_hi": nl_hi})

    orden = [r["code"] for r in sorted(filas_v, key=lambda r: r["d_pt"])]
    pos = {c: i for i, c in enumerate(orden)}
    filas_v.sort(key=lambda r: pos[r["code"]])
    filas_n.sort(key=lambda r: pos[r["code"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharey=True,
                                   layout="constrained")
    _graficar_forest_comparado(ax1, filas_v, xlim=(-1.1, 1.35),
                               xlabel=r"Horas en $h=4$ (%)")
    _graficar_forest_comparado(ax2, filas_n, xlim=(-1.1, 1.35),
                               xlabel=r"Horas en $h=0$ (%)")
    ax1.set_title("A. Choque IST (+V)")
    ax2.set_title("B. Choque tecnológico neutro")
    ax2.plot([], [], "o-", color=TINTA, ms=3.2, lw=1.1, label=r"$\Delta h_t$")
    ax2.plot([], [], "s--", color=NOTA, ms=3.0, mfc=FONDO, mec=NOTA, lw=0.9,
             label=r"$h_t$ p.c.")
    ax2.legend(loc="lower right", frameon=True, facecolor=FONDO, edgecolor=REJILLA,
               fontsize=6.6)
    guardar(fig, "fig_fisher_paises.pdf")


# ranura: ancha  usos: Slides05 regimen discreto vs suave
def fig_regimen_discreto_vs_suave(refresh: bool = False) -> None:
    """41. Umbral discreto vs transición logística en Ramey–Zubairy (2018).

    Panel A: función de peso F(u_{t-1}) para escalón u>=6.5 vs logística
    (γ=3 y γ=1.5). Panel B: LP-IV dependiente de estado (interact='all',
    state_lag=1, 1890–2015) a h=8: holgura vs sin holgura y F efectivo.
    """
    from puremacro.lp.state_dep import lp_state_dep_iv

    d = datos_rz(refresh=refresh)
    hs = [4, 8, 12, 16]
    specs = [
        ("Umbral", dict(transition="threshold", threshold=6.5)),
        ("Logística\nγ = 3", dict(transition="logistic", gamma=3.0, threshold=6.5)),
        ("Logística\nγ = 1,5", dict(transition="logistic", gamma=1.5, threshold=6.5)),
    ]
    h8_rows = []
    for nombre, kw in specs:
        res = lp_state_dep_iv(d, y="y", x="g", z="news", state="unemp",
                              horizons=hs, n_lags=4, interact="all",
                              cumulative=True, state_lag=1, ci=0.90, **kw)
        r8 = res[res["h"] == 8].iloc[0]
        h8_rows.append((nombre, r8))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"],
                                   gridspec_kw={"width_ratios": [1.05, 1.0]},
                                   layout="constrained")

    ugrid = np.linspace(2.0, 15.0, 300)
    sd_u = float(d["unemp"].std())
    ax1.axvline(6.5, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax1.step(ugrid, (ugrid >= 6.5).astype(float), where="post",
             label=r"Umbral $u\geq 6,5$", **{**S1, "linewidth": 1.6})
    f3 = 1.0 / (1.0 + np.exp(-3.0 * (ugrid - 6.5) / sd_u))
    f15 = 1.0 / (1.0 + np.exp(-1.5 * (ugrid - 6.5) / sd_u))
    ax1.plot(ugrid, f3, label=r"Logística $\gamma=3$", **{**S2, "linewidth": 1.4})
    ax1.plot(ugrid, f15, label=r"Logística $\gamma=1,5$", **{**S3, "linewidth": 1.4})
    ax1.annotate("c = 6,5%", xy=(6.5, 0.96), xytext=(7.0, 0.92),
                 color=NOTA, fontsize=6.6, va="top")
    ax1.set_title("A. Peso de holgura F(u)")
    ax1.set_xlabel("Tasa de desempleo (%)")
    ax1.set_ylabel("F(u)")
    ax1.set_ylim(-0.04, 1.08)
    ax1.legend(loc="lower right", frameon=True, facecolor=FONDO, edgecolor=REJILLA,
               fontsize=6.4)

    x = np.arange(len(h8_rows))
    ax2.axhline(1.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax2.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    for i, (nm, r8) in enumerate(h8_rows):
        ax2.plot([i - 0.14, i - 0.14], [r8["lo_H"], r8["hi_H"]],
                 color=TINTA, lw=1.4, ls="-")
        ax2.plot(i - 0.14, r8["beta_H"], "o", ms=4.2, color=TINTA,
                 label="Holgura (IC 90%)" if i == 0 else None)
        ax2.plot([i + 0.14, i + 0.14], [r8["lo_L"], r8["hi_L"]], color=NOTA, lw=1.2, ls="--")
        ax2.plot(i + 0.14, r8["beta_L"], "s", ms=3.8, mfc=FONDO, mec=NOTA, mew=1.0,
                 label="Sin holgura" if i == 0 else None)
        ax2.annotate(f"F:{r8['first_stage_f_H']:.0f}|{r8['first_stage_f_L']:.0f}",
                     xy=(i, min(r8["lo_H"], r8["lo_L"])), xytext=(0, -8),
                     textcoords="offset points", ha="center", va="top",
                     color=NOTA, fontsize=6.2)
    ax2.set_xticks(x, [nm for nm, _ in h8_rows], fontsize=6.8)
    ax2.set_xlim(-0.5, len(h8_rows) - 0.5)
    ax2.set_ylim(0.10, 1.15)
    ax2.set_title("B. Multiplicador h=8 (1890–2015)")
    ax2.set_ylabel("Multiplicador acumulado")
    ax2.legend(loc="upper right", frameon=True, facecolor=FONDO, edgecolor=REJILLA,
               fontsize=6.3)
    guardar(fig, "fig_regimen_discreto_vs_suave.pdf")


# ranura: ancha  usos: Slides05 ratios fiscales D/Y vs G/Y
def fig_rz_ratios_fiscales(refresh: bool = False) -> None:
    """42. Nivel D/Y y G/Y (estado fiscal) vs cambio Δ(D/Y) y Δ(G/Y) (impulso).

    Panel A: deuda pública de EUA (credit_gov_gdp BIS, 1947–2026) y cambio
    trimestral. Panel B: gasto público / PIB nominal de RZ (1890–2015) y cambio.
    """
    t01q = pd.read_csv(DATA / "t01_quarterly.csv.gz", compression="gzip",
                       parse_dates=["date"])
    dy = (t01q[(t01q["code"] == "USA") & (t01q["variable"] == "credit_gov_gdp")]
          .set_index("date")["value"].sort_index())
    d_dy = dy.diff().dropna()

    cache_rz = _snapshot_puremacro("rz2018.csv", TAX14_DIR / "rz2018.csv", refresh=refresh)
    rz = pd.read_csv(cache_rz, parse_dates=["date"]).set_index("date").sort_index()
    rz = rz.loc["1890-01-01":"2015-12-31"]
    gy = 100.0 * rz["ngov"] / rz["ngdp"]
    d_gy = gy.diff().dropna()

    import matplotlib.dates as mdates

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    for ax, lvl, dif, tit, y1, y2, eps in [
        (ax1, dy, d_dy, "A. Deuda/PIB EUA (BIS 1947–2026)",
         "Nivel D/Y (% PIB)", r"$\Delta(D/Y)$ (pp/trim.)",
         [(pd.Timestamp("2009-01-01"), 9.5, "CFG"),
          (pd.Timestamp("2020-04-01"), 13.5, "COVID")]),
        (ax2, gy, d_gy, "B. Gasto/PIB EUA (RZ 1890–2015)",
         "Nivel G/Y (% PIB)", r"$\Delta(G/Y)$ (pp/trim.)",
         [(pd.Timestamp("1944-04-01"), 48.0, "2GM"),
          (pd.Timestamp("1918-07-01"), 32.5, "1GM")]),
    ]:
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["left"].set_visible(False)
        ax_r.spines["right"].set_color(REJILLA)
        ax_r.fill_between(dif.index, 0.0, dif.values, color=NOTA, alpha=0.38,
                          lw=0, zorder=1)
        ax_r.axhline(0.0, color=SPINE, lw=0.6, ls=":", zorder=1)
        ax_r.set_ylabel(y2, color=NOTA, fontsize=6.6)
        ax_r.tick_params(axis="y", colors=NOTA, labelsize=6.2)

        ax.plot(lvl.index, lvl.values, zorder=4, label="Nivel (izq.)",
                **{**S1, "linewidth": 1.35})
        ax.set_ylabel(y1, fontsize=6.8)
        ax.set_title(tit)
        ax.set_zorder(ax_r.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.xaxis.set_major_locator(mdates.YearLocator(20))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for dt, val, lbl in eps:
            if dt <= lvl.index.max():
                target_ax = ax_r if "CFG" in lbl or "COVID" in lbl else ax
                target_ax.annotate(lbl, xy=(dt, val), xytext=(0, 3),
                                   textcoords="offset points", ha="center",
                                   color=NOTA, fontsize=6.2,
                                   path_effects=_halo(FONDO))
    ax1.fill_between([], [], [], color=NOTA, alpha=0.38, label=r"$\Delta$ (der.)")
    ax1.legend(loc="upper left", frameon=True, facecolor=FONDO, edgecolor=REJILLA,
               fontsize=6.2)
    ax1.set_ylim(20, 138)
    ax2.set_ylim(0, 56)
    guardar(fig, "fig_rz_ratios_fiscales.pdf")


# ranura: ancha  usos: Slides05 EPU comparado internacional
def fig_epu_paises(refresh: bool = False) -> None:
    """43. Respuesta de la producción industrial a choques de EPU (12 países).

    VAR(12) mensual [EPU_z, 100·log IP], Cholesky (EPU primero), <=2019M12.
    Panel A: IRFs comparadas. Panel B: caída máxima (h<=24) e IC 68%.
    """
    from puremacro.fetch.epu import fetch as fetch_epu
    from puremacro.var.identify.cholesky import cholesky_svar

    epu_long = fetch_epu(refresh=refresh)
    epu_w = (epu_long.assign(date=pd.to_datetime(epu_long["date"]))
             .pivot_table(index="date", columns="code", values="value").sort_index())
    t01m = pd.read_csv(DATA / "t01_monthly.csv.gz", compression="gzip",
                       parse_dates=["date"])
    ip_m = (t01m[t01m["variable"] == "ip"]
            .pivot(index="date", columns="code", values="value").sort_index())

    paises = ["USA", "MEX", "CAN", "GBR", "DEU", "FRA",
              "ITA", "ESP", "JPN", "KOR", "BRA", "CHL"]
    H = 24
    hs = np.arange(H + 1)
    irfs, filas = {}, []
    for cc in paises:
        if cc not in ip_m.columns or cc not in epu_w.columns:
            continue
        sub = pd.concat({"epu": epu_w[cc], "ip": ip_m[cc]}, axis=1).loc[:"2019-12-31"].dropna()
        if len(sub) < 72:
            continue
        z = (sub["epu"] - sub["epu"].mean()) / sub["epu"].std()
        Y = np.column_stack([z.to_numpy(), 100.0 * np.log(sub["ip"].to_numpy())])
        sv = cholesky_svar(Y, p=12, horizon=H, n_boot=300, ci=0.68, seed=0)
        pt = sv.irf_point[:, 1, 0]
        k = int(np.argmin(pt))
        irfs[cc] = pt
        filas.append({
            "code": cc, "h_min": k,
            "pt": float(pt[k]),
            "lo": float(sv.irf_lower[k, 1, 0]),
            "hi": float(sv.irf_upper[k, 1, 0]),
        })
    filas.sort(key=lambda r: r["pt"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"],
                                   gridspec_kw={"width_ratios": [1.1, 1.0]},
                                   layout="constrained")
    destacados = {"MEX": S1, "USA": S2, "DEU": S3, "JPN": S4}
    ax1.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    for cc, pt in irfs.items():
        if cc in destacados:
            ax1.plot(hs, pt, label=cc, zorder=4, **destacados[cc])
        else:
            ax1.plot(hs, pt, color=REJILLA, alpha=0.65, lw=0.65, ls="-", zorder=2)
    ax1.set_title("A. Trayectoria de la IP (0–24 meses)")
    ax1.set_xlabel("Meses tras choque (+1 d.e. EPU)")
    ax1.set_ylabel("Producción industrial (%)")
    ax1.set_xticks([0, 6, 12, 18, 24])
    ax1.set_ylim(top=0.52)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor=FONDO,
               edgecolor=REJILLA, fontsize=6.0, handlelength=2.0, columnspacing=1.0)

    ypos = np.arange(len(filas))
    ax2.axvline(0.0, color=SPINE, lw=0.8, zorder=1)
    for y, row in zip(ypos, filas):
        es_hl = row["code"] in ("MEX", "USA")
        col = TINTA if es_hl else NOTA
        ax2.plot([row["lo"], row["hi"]], [y, y], color=col,
                 lw=1.1 if es_hl else 0.8, ls="-")
        ax2.plot(row["pt"], y, "o" if row["code"] == "MEX" else "s",
                 ms=3.6 if es_hl else 2.8, color=col, zorder=3)
    ax2.set_yticks(ypos, [f"{r['code']} ({r['h_min']}m)" for r in filas], fontsize=6.2)
    ax2.set_ylim(-0.6, len(filas) - 0.4)
    ax2.set_title("B. Caída máxima e IC 68%")
    ax2.set_xlabel("Mínimo de la IP (%)")
    guardar(fig, "fig_epu_paises.pdf")



# ranura: media  usos: Slides05 marco 71
def fig_ltui_banxico(refresh: bool = False) -> None:
    """37. La postura de Banxico leída de sus anuncios, con recesiones MEX.

    ATAJO DE DATOS declarado: nada de scraping; se usa el parquet
    procesado banxico_stance_monthly.parquet. Los parquets locales NO
    traen índices LTUI up/down — traen la dirección de cada anuncio
    (+1 restrictiva / −1 expansiva) y banxico_stance_signed, que es la
    SUMA MÓVIL DE 6 MESES de esa dirección (no una acumulación: por eso
    va acotada en [−6, +6]); los títulos de panel lo declaran. El nombre
    del PDF (fig_ltui_banxico.pdf) es histórico y NO describe lo que se
    dibuja; se conserva porque lo citan los .tex. Recesiones de México:
    fechas clásicas aproximadas (_REC_MEX), anotadas como "recesión".
    Dibujo: dos paneles apilados a media lámina; sin título ni fuente.
    """
    df = datos_banxico(refresh=refresh)
    stance = df["banxico_stance_signed"].dropna()
    direc = df["banxico_direction"].dropna()
    cambios = direc[direc != 0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=LAMINA["media"], sharex=True,
                                   layout="constrained")
    for ax in (ax1, ax2):
        sombrear_recesiones_mex(ax)
    ax1.axhline(0.0, color=SPINE, lw=0.8)
    ax1.plot(stance.index, stance.values, drawstyle="steps-post",
             **{**S1, "linewidth": 1.1})
    ax1.set_title("Postura: suma móvil de 6 meses")
    ax1.set_yticks([-6, -3, 0, 3, 6])
    ax1.set_ylim(-7.2, 7.2)
    ax1.annotate("+ restrictiva", xy=(0.99, 0.97), xycoords="axes fraction",
                 color=NOTA, ha="right", va="top")
    ax1.annotate("− expansiva", xy=(0.99, 0.03), xycoords="axes fraction",
                 color=NOTA, ha="right", va="bottom")
    # Las bandas se nombran una vez, en la más ancha (2000–2003), por
    # abajo: la escalera no baja de −2 ahí y arriba sube a +6 en 2003–04.
    ax1.annotate("recesión", xy=(pd.Timestamp("2002-02-01"), -6.9),
                 color=NOTA, ha="center", va="bottom")


    ax2.axhline(0.0, color=SPINE, lw=0.8)
    ax2.vlines(cambios.index, 0, cambios.values, color=TINTA, lw=0.7)
    ax2.set_title("Dirección de cada anuncio (±1)")
    ax2.set_yticks([-1, 0, 1])
    ax2.set_ylim(-1.5, 1.5)
    ax2.set_xlim(stance.index.min() - pd.Timedelta(days=120),
                 stance.index.max() + pd.Timedelta(days=120))
    ax2.set_xticks([pd.Timestamp(f"{a}-01-01") for a in range(2000, 2027, 5)])
    ax2.set_xticklabels([str(a) for a in range(2000, 2027, 5)])
    guardar(fig, "fig_ltui_banxico.pdf")



# ===========================================================================
# Tanda 5 — figuras de MODELO (Python puro, sin Dynare)
# ===========================================================================
# Convención de estas cuatro figuras: NO leen datos; resuelven un modelo y
# grafican su IRF/transición con el mismo sistema B&N (S1–S4, titular,
# etiqueta_directa, BANDA). La "vía de solución" de cada una está en su
# docstring y se declara en la nota de fuente al pie de la figura.


def _neoclasico_ss(a: float, p: dict) -> dict:
    """Estado estacionario del modelo neoclásico con trabajo endógeno (A2).

    Preferencias u = log c + gamma·log(n − l); tecnología y = a k^α l^{1−α};
    Euler ⇒ k/y = α/(1/β − 1 + δ). Cierre analítico (sin iterar).
    """
    alpha, beta, gamma, delta, n = (p["alpha"], p["beta"], p["gamma"],
                                    p["delta"], p["n"])
    R = 1.0 / beta - 1.0 + delta
    ky = alpha / R
    kl = (a * alpha / R) ** (1.0 / (1.0 - alpha))   # k/l
    cy = 1.0 - delta * ky                           # c/y
    Bc = gamma * cy / (1.0 - alpha)                 # (n − l)/l
    l = n / (1.0 + Bc)
    k = kl * l
    y = a * k ** alpha * l ** (1.0 - alpha)
    return dict(k=k, c=cy * y, y=y, l=l)


# ranura: ancha  usos: Slides08mav.tex (marco 8, «Un choque de margen contrae trabajo, inversión y producto»)
def fig_monopolistic_irf(refresh: bool = False) -> None:
    """38. IRF de un RBC con competencia monopolista ante un choque al margen.

    VÍA DE SOLUCIÓN: linealización a mano del RBC con markup (frames
    'Competencia monopolista con ciclos reales' y 'El problema del productor
    intermedio' de B2) y solución del sistema lineal de expectativas
    racionales con el método QZ de Klein (2000),
    ``puremacro.dsge.klein.klein_solve`` — sin Dynare. El margen entra como
    φ^{-1} en los precios de los factores (w = φ^{-1}(1−α)y/l,
    r_k = φ^{-1}α y/k), de modo que un choque a φ_t actúa como una cuña
    contractiva sobre la demanda de factores.

    Variables z = [k(−1), m, c, l] con m = log φ; n_pre = 2 (capital y el
    AR(1) del margen son predeterminadas), n_fwd = 2 (consumo y trabajo son
    de control). Ecuaciones: transición del capital (recurso), AR(1) del
    margen, Euler del consumo (forward) y oferta de trabajo (estática).

    CALIBRACIÓN trimestral estándar: β=0.99, α=0.33, δ=0.025 (dados);
    σ=1 (log consumo), ν=1 (Frisch≈2 con l_ss=1/3), margen φ=1.2 y
    ρ_φ=0.9. El choque es de +1% al margen; la respuesta es lineal (escala
    libre), así que se lee como "% ante un choque de 1% a φ".

    DIBUJO: una fila de cuatro paneles a ranura «ancha» (producto, horas,
    inversión y el propio margen), cada uno con su escala y el impacto
    anotado. Sin título ni nota de fuente: el mensaje y la calibración van
    en la lámina.
    """
    from puremacro.dsge.klein import klein_solve

    beta, alpha, delta = 0.99, 0.33, 0.025
    sigma, nu = 1.0, 1.0
    phi, rho_phi = 1.2, 0.9
    l_ss = 1.0 / 3.0
    r_k = 1.0 / beta - 1.0 + delta
    sk = alpha / (phi * r_k)          # k/y
    sc = 1.0 - delta * sk             # c/y (c+i=y, i=δk)
    chi = nu * l_ss / (1.0 - l_ss)    # curvatura de la oferta de trabajo
    kappa = beta * r_k                # peso del retorno en el Euler linealiz.
    a_k = (alpha + (1.0 - delta) * sk) / sk

    A = np.zeros((4, 4)); B = np.zeros((4, 4)); C = np.zeros((4, 1))
    # (0) transición del capital: k_t = a_k k(−1) − (sc/sk) c + ((1−α)/sk) l
    A[0, 0] = 1.0
    B[0, 0] = a_k; B[0, 2] = -(sc / sk); B[0, 3] = (1.0 - alpha) / sk
    # (1) AR(1) del margen: m' = ρ_φ m + ε
    A[1, 1] = 1.0; B[1, 1] = rho_phi; C[1, 0] = 1.0
    # (2) Euler: c' + (κ/σ)m' + (κ/σ)(1−α)k_t − (κ/σ)(1−α)l' = c
    ks = kappa / sigma
    A[2, 0] = ks * (1.0 - alpha); A[2, 1] = ks; A[2, 2] = 1.0
    A[2, 3] = -ks * (1.0 - alpha); B[2, 2] = 1.0
    # (3) oferta de trabajo (estática): σc + (χ+α)l − α k(−1) + m = 0
    B[3, 0] = alpha; B[3, 1] = -1.0; B[3, 2] = -sigma; B[3, 3] = -(chi + alpha)

    sol = klein_solve(A, B, n_pre=2, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}); "
                           "revisar la linealización del RBC monopolista")
    G, F = sol.G, sol.F

    H = 21
    x = np.array([0.0, 1.0])   # impacto: k(−1)=0, m_0=1 (choque de 1% a φ)
    Y = np.zeros(H); Lh = np.zeros(H); INV = np.zeros(H); M = np.zeros(H)
    for t in range(H):
        kprev, m = x[0], x[1]
        c, l = F @ x
        Y[t] = alpha * kprev + (1.0 - alpha) * l
        xn = G @ x
        INV[t] = (xn[0] - (1.0 - delta) * kprev) / delta
        Lh[t], M[t] = l, m
        x = xn
    if Y[0] >= 0:
        raise RuntimeError(f"el producto en impacto debería CAER; salió "
                           f"{Y[0]:+.3f} — revisar signo del choque de margen")

    from matplotlib.ticker import MaxNLocator

    hs = np.arange(H)
    fig, axes = plt.subplots(1, 4, figsize=LAMINA["ancha"], sharex=True,
                             layout="constrained")
    paneles = (
        (axes[0], Y,   "Producto"),
        (axes[1], Lh,  "Horas"),
        (axes[2], INV, "Inversión"),
        (axes[3], M,   "Margen ℳ"),
    )
    for ax, serie, titulo in paneles:
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
        ax.plot(hs, serie, marker="o", markevery=[0], ms=3.0, zorder=3, **S1)
        ax.set_title(titulo)
        # El impacto se anota en la esquina libre: la línea vuelve a cero por
        # el extremo opuesto, y el margen extra del eje deja sitio al texto
        # sin que pise el marcador del impacto.
        lo, hi = min(0.0, serie.min()), max(0.0, serie.max())
        alto = hi - lo
        if serie[0] < 0:
            ax.set_ylim(lo - 0.34 * alto, hi + 0.06 * alto)
            xy, va = (0.97, 0.03), "bottom"
        else:
            ax.set_ylim(lo - 0.06 * alto, hi + 0.34 * alto)
            xy, va = (0.97, 0.97), "top"
        ax.annotate(menos(f"impacto\n{serie[0]:+.2f}%"), xy=xy,
                    xycoords="axes fraction", ha="right", va=va, color=NOTA)
        ax.set_xticks(hs[::10])
        ax.set_xlabel("Trimestres")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    axes[0].set_ylabel("% de desviación")
    guardar(fig, "fig_monopolistic_irf.pdf")



# ranura: ancha  usos: Slides04mav.tex (marco 49, lámina completa); Slides03mav.tex (marco 11, hoy en media columna: ver nota)
def fig_irf_sigma_rbc(refresh: bool = False) -> None:
    """39. GIRF de un RBC no lineal con volatilidad estocástica a un salto de σ.

    VÍA DE SOLUCIÓN: modelo NO lineal (utilidad CRRA + ocio,
    u = c^{1−σ}/(1−σ) + μ(1−l)^{1−ν}/(1−ν); frames 'Choques a la
    incertidumbre' de A4) resuelto GLOBALMENTE por iteración de la función de
    política sobre la ecuación de Euler (numpy puro), con la log-PTF
    a_{t+1}=ρ_a a_t + e^{σ_t}ε_{t+1} y volatilidad de DOS ESTADOS
    (σ_bajo/σ_alto) gobernada por una cadena de Markov — la aproximación de
    dos estados del proceso AR(1) de σ_t del frame. La volatilidad es un
    ESTADO del problema, así que la política c(k,a,σ) depende de σ: esa
    dependencia ES el canal de precaución.

    A PRIMER ORDEN el efecto de un choque a σ_t es EXACTAMENTE CERO
    (equivalencia cierta) — por eso Dynare necesita order=3. Aquí lo medimos
    como IRF GENERALIZADA (Koop–Pesaran–Potter): simulamos muchas
    trayectorias y comparamos E[respuesta | σ salta a alto en t=0] contra la
    baseline E[respuesta | σ se queda bajo]. Números aleatorios comunes +
    antitéticos para aislar el término de precaución (de segundo orden en
    adelante) del ruido Monte Carlo. La respuesta es MINÚSCULA (centésimas de
    punto): justo el contraste con la caída y rebote de la producción que
    Bloom (2009) documenta en los datos.

    CALIBRACIÓN: β=0.99, α=0.33, δ=0.025, σ=2, ν=2, ρ_a=0.95; σ media con
    e^{σ}=0.007 (d.e. de la innovación de PTF ≈0.7%), estado alto ≈2.5× el
    bajo, persistencia de la volatilidad ρ_σ=0.9 (Markov de 2 estados);
    l_ss=1/3 fija μ. Semilla np.random.default_rng(20260723).

    DIBUJO: tres paneles en una fila a ranura «ancha» (las escalas difieren
    en un orden de magnitud, así que no caben en un solo panel); la única
    anotación es el aviso de escala. Sin título ni nota de fuente.
    """
    from scipy.interpolate import RegularGridInterpolator

    alpha, beta, delta = 0.33, 0.99, 0.025
    sigma, nu = 2.0, 2.0
    rho_a = 0.95
    l_ss = 1.0 / 3.0
    sbar = np.log(0.007)
    d = 0.458                                   # e^{2d} ≈ 2.5 (alto/bajo)
    std_states = np.exp(np.array([sbar - d, sbar + d]))
    pstay = 0.95                                # ρ_σ = 2·pstay − 1 = 0.90
    P = np.array([[pstay, 1 - pstay], [1 - pstay, pstay]])

    R = 1.0 / beta - 1.0 + delta
    k_ss = (alpha / R) ** (1.0 / (1.0 - alpha)) * l_ss
    y_ss = k_ss ** alpha * l_ss ** (1.0 - alpha)
    c_ss = y_ss - delta * k_ss
    i_ss = delta * k_ss
    w_ss = (1.0 - alpha) * y_ss / l_ss
    mu = c_ss ** (-sigma) * w_ss * (1.0 - l_ss) ** nu   # fija l_ss=1/3

    def solve_l(a, k, c):
        """Oferta de trabajo estática: μ(1−l)^{−ν}l^{α}=c^{−σ}(1−α)a k^{α}.
        Bisección vectorizada (LHS crece de 0 a ∞ en (0,1))."""
        rhs = c ** (-sigma) * (1.0 - alpha) * a * k ** alpha
        lo = np.full_like(rhs, 1e-6); hi = np.full_like(rhs, 1.0 - 1e-6)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            up = mu * (1.0 - mid) ** (-nu) * mid ** alpha > rhs
            hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
        return 0.5 * (lo + hi)

    nk, na = 25, 11
    kgrid = np.linspace(0.7 * k_ss, 1.3 * k_ss, nk)
    sda = std_states[1] / np.sqrt(1 - rho_a ** 2)
    lagrid = np.linspace(-3.2 * sda, 3.2 * sda, na)
    KK, AA = np.meshgrid(kgrid, np.exp(lagrid), indexing="ij")
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(7)
    gh_w = gh_w / np.sqrt(2 * np.pi)            # E[f(N(0,1))] = Σ w_i f(x_i)

    Cpol = [np.full_like(KK, c_ss) for _ in range(2)]
    for it in range(1500):
        interps = [RegularGridInterpolator((kgrid, lagrid), Cpol[sv],
                   bounds_error=False, fill_value=None) for sv in range(2)]
        newC = []; maxdiff = 0.0
        for sv in range(2):
            c = Cpol[sv]
            l = solve_l(AA, KK, c)
            y = AA * KK ** alpha * l ** (1.0 - alpha)
            kp = np.clip((1.0 - delta) * KK + y - c, kgrid[0], kgrid[-1])
            rhs = np.zeros_like(c)
            for svp in range(2):
                for m in range(len(gh_x)):
                    lap = rho_a * np.log(AA) + std_states[sv] * gh_x[m]
                    lap_c = np.clip(lap, lagrid[0], lagrid[-1])
                    cp = interps[svp](np.stack([kp.ravel(), lap_c.ravel()],
                                               axis=1)).reshape(KK.shape)
                    cp = np.maximum(cp, 1e-6)
                    ap = np.exp(lap)
                    lp = solve_l(ap, kp, cp)
                    mpk = alpha * ap * kp ** (alpha - 1.0) * lp ** (1.0 - alpha)
                    rhs += gh_w[m] * P[sv, svp] * cp ** (-sigma) * \
                        (mpk + 1.0 - delta)
            cnew = (beta * rhs) ** (-1.0 / sigma)
            maxdiff = max(maxdiff, float(np.abs(cnew - c).max()))
            newC.append(cnew)
        Cpol = [0.5 * Cpol[sv] + 0.5 * newC[sv] for sv in range(2)]
        if maxdiff < 1e-8:
            break
    else:
        raise RuntimeError("la iteración de la política del RBC con "
                           "volatilidad estocástica no convergió")
    interps = [RegularGridInterpolator((kgrid, lagrid), Cpol[sv],
               bounds_error=False, fill_value=None) for sv in range(2)]

    def step(k, la, sv):
        pts = np.stack([np.clip(k, kgrid[0], kgrid[-1]),
                        np.clip(la, lagrid[0], lagrid[-1])], axis=1)
        c = np.empty_like(k)
        for s in range(2):
            mask = sv == s
            if mask.any():
                c[mask] = interps[s](pts[mask])
        c = np.maximum(c, 1e-6)
        a = np.exp(la)
        l = solve_l(a, k, c)
        y = a * k ** alpha * l ** (1.0 - alpha)
        kp = np.clip((1.0 - delta) * k + y - c, kgrid[0], kgrid[-1])
        return c, l, kp - (1.0 - delta) * k, kp

    H, N = 24, 40000
    rng = np.random.default_rng(20260723)

    def run(sv0, z, u):
        k = np.full(N, k_ss); la = np.zeros(N); sv = np.full(N, sv0)
        Cs = np.zeros((H, N)); Ls = np.zeros((H, N)); Is = np.zeros((H, N))
        for t in range(H):
            c, l, inv, kp = step(k, la, sv)
            Cs[t], Ls[t], Is[t] = c, l, inv
            la = rho_a * la + std_states[sv] * z[t]   # σ del periodo actual
            k = kp
            sv = np.where(u[t] < pstay, sv, 1 - sv)   # Markov, uniformes comp.
        return Cs, Ls, Is

    Z = rng.standard_normal((H, N)); U = rng.random((H, N))
    accC = accL = accI = 0.0
    for zs in (1.0, -1.0):                    # antitéticos
        Cb, Lb, Ib = run(0, zs * Z, U)        # baseline: σ bajo
        Cx, Lx, Ix = run(1, zs * Z, U)        # choque: σ alto en t=0
        accC += Cx.mean(1) - Cb.mean(1)
        accL += Lx.mean(1) - Lb.mean(1)
        accI += Ix.mean(1) - Ib.mean(1)
    gC = 100.0 * accC / 2.0 / c_ss
    gL = 100.0 * accL / 2.0 / l_ss
    gI = 100.0 * accI / 2.0 / i_ss

    from matplotlib.ticker import MaxNLocator

    hs = np.arange(H)
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharex=True,
                             layout="constrained")
    paneles = ((axes[0], gI, "Inversión"),
               (axes[1], gL, "Horas"),
               (axes[2], gC, "Consumo"))
    for ax, g, titulo in paneles:
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
        ax.plot(hs, g, marker="o", markevery=[0], ms=3.0, zorder=3, **S1)
        ax.set_title(titulo)
        ax.set_xticks(hs[::8])
        ax.set_xlabel("Trimestres")
        ax.margins(y=0.10)          # que el marcador del impacto no toque el borde
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    axes[0].set_ylabel("GIRF, % del e.e.")
    # La lectura que importa es la escala; va en la esquina libre del panel
    # de consumo (bajo la línea de cero: la serie sube hacia la derecha).
    axes[2].annotate("escala: centésimas\nde punto", xy=(0.97, 0.03),
                     xycoords="axes fraction", ha="right", va="bottom",
                     color=NOTA)
    guardar(fig, "fig_irf_sigma_rbc.pdf")



# ranura: media  usos: Slides02mav.tex (diagrama de fases con oferta laboral endógena)
def fig_phase_diagram(refresh: bool = False) -> None:
    """40. Diagrama de fase (k_{t-1}, c_t) en tiempo discreto con oferta laboral endógena."""
    from scipy.optimize import brentq

    d = _cargar_a2_resumen()["diagrama_fases"]
    alpha = float(d["params"]["alpha"])
    beta = float(d["params"]["beta"])
    delta = float(d["params"]["delta"])
    gamma = float(d["params"]["gamma"])
    kstar = float(d["ss"]["k"])
    cstar = float(d["ss"]["c"])
    slope_lin = float(d["linear"]["slope_c_k"])
    halo = _halo(FONDO)

    kk = np.asarray(d["k_grid"], dtype=float)
    c_dk0 = np.asarray(d["c_dk0"], dtype=float)
    c_dc0 = np.asarray([np.nan if v is None else float(v) for v in d["c_dc0"]], dtype=float)
    sk = np.asarray(d["saddle_k"], dtype=float)
    sc = np.asarray(d["saddle_c"], dtype=float)

    def _l_endog(kv: float, cv: float) -> float:
        return float(brentq(lambda lv: gamma * cv * (lv ** alpha) - (1.0 - alpha) * (kv ** alpha) * (1.0 - lv), 1e-8, 1.0 - 1e-8))

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")

    # Campo vectorial exacto (Δk_t, Δc_{t+1}) con oferta laboral endógena
    kg = np.linspace(0.9, 5.3, 7)
    cg = np.linspace(0.22, 1.15, 6)
    KG, CG = np.meshgrid(kg, cg)
    dK = np.zeros_like(KG)
    dC = np.zeros_like(CG)
    for r in range(KG.shape[0]):
        for col in range(KG.shape[1]):
            kv, cv = float(KG[r, col]), float(CG[r, col])
            lv = _l_endog(kv, cv)
            yv = (kv ** alpha) * (lv ** (1.0 - alpha))
            kn = yv + (1.0 - delta) * kv - cv
            dK[r, col] = kn - kv
            if kn > 0.08:
                cn = float(brentq(
                    lambda cp: cp - beta * cv * (alpha * (kn ** (alpha - 1.0)) * (_l_endog(kn, cp) ** (1.0 - alpha)) + 1.0 - delta),
                    1e-6, 4.0
                ))
                dC[r, col] = cn - cv
    nrm = np.hypot(dK / 5.8, dC / 1.25) + 1e-12
    ax.quiver(KG, CG, (dK / 5.8) / nrm, (dC / 1.25) / nrm,
              color=tono(0.45), angles="xy", scale=15.5, width=0.005,
              headwidth=3.8, headlength=4.6, zorder=1)

    ax.plot(kk, c_dk0, **{**S2, "linewidth": 1.35}, zorder=3)
    m_dc = np.isfinite(c_dc0) & (c_dc0 >= 0.05) & (c_dc0 <= 1.25)
    ax.plot(kk[m_dc], c_dc0[m_dc], **{**S3, "linewidth": 1.3}, zorder=3)

    # Senda de silla exacta y regla lineal local
    ax.plot(sk, sc, **{**S1, "linewidth": 1.65}, zorder=5)
    c_lin = cstar + slope_lin * (sk - kstar)
    ax.plot(sk, c_lin, **{**S4, "linewidth": 1.15}, zorder=4)
    ax.plot([kstar], [cstar], "o", ms=5.5, mfc=FONDO, mec=TINTA, mew=1.3, zorder=6)

    ax.annotate("Δk = 0", xy=(5.15, float(np.interp(5.15, kk, c_dk0))),
                xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                fontsize=6.1, color=TEXTO).set_path_effects(halo)
    ax.annotate("Δc = 0", xy=(1.55, float(np.interp(1.55, kk[m_dc], c_dc0[m_dc]))),
                xytext=(5, 2), textcoords="offset points", ha="left", va="bottom",
                fontsize=6.1, color=TEXTO).set_path_effects(halo)
    ax.annotate("senda de silla\n(no lineal y lineal)", xy=(1.5, float(np.interp(1.5, sk, sc))),
                xytext=(4, -12), textcoords="offset points", ha="left", va="top",
                fontsize=6.0, color=TINTA).set_path_effects(halo)
    ax.annotate("estado\nestacionario", xy=(kstar, cstar),
                xytext=(kstar + 0.85, cstar - 0.28), ha="left", va="top",
                fontsize=6.0, color=TINTA, arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)

    ax.set_xlabel(r"Capital heredado  $k_{t-1}$")
    ax.set_ylabel(r"Consumo  $c_t$")
    ax.set_xlim(0.45, 5.8)
    ax.set_ylim(0.08, 1.26)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([0.2, 0.5, 0.8, 1.1])
    guardar(fig, "fig_phase_diagram.pdf")



# ranura: ancha_baja  usos: Slides02mav.tex (marco 34, lámina con texto arriba y abajo)
def fig_neoclasico_pf_irf(refresh: bool = False) -> None:
    """41. IRF de previsión perfecta del neoclásico ante un choque permanente.

    VÍA DE SOLUCIÓN: calca el experimento del frame 'Y Dynare nos permite
    analizar las funciones de impulso-respuesta…' de A2 (un aumento
    permanente de la PTF de a=1 a a=1.02), pero SIN Dynare. Se resuelve la
    transición de previsión perfecta como un problema de contorno de dos
    puntos: se apila el sistema de condiciones de eficiencia (oferta de
    trabajo, Euler, recurso, tecnología) para t=1..T y se resuelve por
    RELAJACIÓN (Newton sobre el sistema apilado, ``scipy.optimize.root``,
    método de Laffargue–Boucekkine–Juillard que también usa el
    ``perfect_foresight_solver`` de Dynare). Capital inicial = estado
    estacionario viejo; condición terminal = Euler cerrado contra el estado
    estacionario nuevo.

    CALIBRACIÓN del frame permanente de A2: α=0.33, β=0.97, γ=1.0, δ=0.06,
    n=1. Es una calibración ANUAL (δ=6% al año, β=0.97 ⇒ r=3.1% anual,
    K/Y=α/(1/β−1+δ)=3.63): el período del modelo es un AÑO, no un trimestre,
    y por eso el eje horizontal se rotula «Años» y Slides02:854 habla de
    «unos veinte años». Las líneas discontinuas marcan el estado
    estacionario inicial y el nuevo (como en el frame). El producto, el
    consumo y el capital suben al nuevo nivel; las horas apenas cambian (el
    choque es NEUTRAL).

    DIBUJO: cuatro paneles en una fila a ranura «ancha_baja» (la lámina
    lleva texto arriba y abajo de la figura); las dos referencias van
    rotuladas directamente en el primer panel y el panel de trabajo anota
    que los dos estados estacionarios coinciden. Sin título ni nota de
    fuente.
    """
    from scipy.optimize import root

    p = dict(alpha=0.33, beta=0.97, gamma=1.0, delta=0.06, n=1.0)
    alpha, beta, gamma, delta, n = (p["alpha"], p["beta"], p["gamma"],
                                    p["delta"], p["n"])
    ss0 = _neoclasico_ss(1.0, p)
    ss1 = _neoclasico_ss(1.02, p)
    a = 1.02
    k0 = ss0["k"]
    T = 160

    def resid(X):
        c, l, k = X[:T], X[T:2 * T], X[2 * T:]
        kprev = np.concatenate([[k0], k[:-1]])
        y = a * kprev ** alpha * l ** (1.0 - alpha)
        r = np.empty(3 * T)
        r[:T] = gamma * c / (n - l) - (1.0 - alpha) * y / l           # oferta l
        r[T:2 * T - 1] = (c[1:] / (beta * c[:-1])
                          - (alpha * y[1:] / k[:-1] + 1.0 - delta))   # Euler
        yT1 = a * k[-1] ** alpha * ss1["l"] ** (1.0 - alpha)
        r[2 * T - 1] = ss1["c"] / (beta * c[-1]) - (
            alpha * yT1 / k[-1] + 1.0 - delta)                        # terminal
        r[2 * T:] = c + k - (1.0 - delta) * kprev - y                 # recurso
        return r

    frac = np.linspace(1.0 / T, 1.0, T)       # guess: interp lineal ss0→ss1
    X0 = np.concatenate([ss0["c"] + (ss1["c"] - ss0["c"]) * frac,
                         ss0["l"] + (ss1["l"] - ss0["l"]) * frac,
                         ss0["k"] + (ss1["k"] - ss0["k"]) * frac])
    res = root(resid, X0, method="hybr", tol=1e-11)
    if not res.success or np.abs(resid(res.x)).max() > 1e-7:
        raise RuntimeError("la relajación de previsión perfecta no convergió "
                           f"(max|r|={np.abs(resid(res.x)).max():.1e})")
    c, l, k = res.x[:T], res.x[T:2 * T], res.x[2 * T:]
    kprev = np.concatenate([[k0], k[:-1]])
    y = a * kprev ** alpha * l ** (1.0 - alpha)

    from matplotlib.ticker import MaxNLocator

    Hplot = 40
    hs = np.arange(Hplot)
    paneles = (
        (r"Producto  $y$", y, ss0["y"], ss1["y"]),
        (r"Consumo  $c$",  c, ss0["c"], ss1["c"]),
        (r"Capital  $k$",  k, ss0["k"], ss1["k"]),
        (r"Trabajo  $l$",  l, ss0["l"], ss1["l"]),
    )
    fig, axes = plt.subplots(1, 4, figsize=LAMINA["ancha_baja"], sharex=True,
                             layout="constrained")
    for ax, (titulo, serie, v0, v1) in zip(axes, paneles):
        ax.axhline(v0, **{**S4, "linewidth": 1.1}, zorder=2)
        ax.axhline(v1, **{**S2, "linewidth": 1.1}, zorder=2)
        ax.plot(hs, serie[:Hplot], marker="o", markevery=[0], ms=3.0,
                zorder=4, **S1)
        ax.set_title(titulo)
        # Margen vertical: la brecha entre estados estacionarios o, cuando
        # coinciden (trabajo), la mitad del recorrido de la serie.
        smin, smax = serie[:Hplot].min(), serie[:Hplot].max()
        rng = max(abs(v1 - v0), 0.5 * (smax - smin), 1e-6)
        ax.set_ylim(min(v0, v1, smin) - 0.55 * rng,
                    max(v0, v1, smax) + 0.65 * rng)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xlabel("Años")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    axes[0].annotate("nuevo e.e.", xy=(Hplot - 1, ss1["y"]),
                     xytext=(0, 3), textcoords="offset points",
                     color=NOTA, ha="right", va="bottom")
    axes[0].annotate("e.e. inicial", xy=(Hplot - 1, ss0["y"]),
                     xytext=(0, -3), textcoords="offset points",
                     color=NOTA, ha="right", va="top")
    # «mismo e.e.» y no «e.e. inicial = nuevo»: el rótulo largo era más
    # ancho que el panel y se salía por la espina del eje y.
    axes[3].annotate("mismo e.e.", xy=(Hplot - 1, ss0["l"]),
                     xytext=(0, -3), textcoords="offset points",
                     color=NOTA, ha="right", va="top")
    guardar(fig, "fig_neoclasico_pf_irf.pdf")



# ===========================================================================
# Tanda 6 — figuras del RBC del mazo A4 (Python puro, sin Dynare ni MATLAB)
#
# Reproducen en B&N las capturas de color de Dynare del mazo A4: el modelo
# neoclásico estocástico (RBC) con choque neutral a la PTF (a_t), choque no
# neutral / específico a la inversión (q_t) y, en la versión fiscal, choques
# a los impuestos (τ_t) y al gasto público (g_t). Cada modelo se LINEALIZA A
# MANO (frames 'Solución por log-linealización', 'Choques neutrales y no
# neutrales' y 'Choques tecnológicos y fiscales' de A4) y se resuelve con el
# método QZ de Klein (2000), ``puremacro.dsge.klein.klein_solve`` — no con
# Dynare. Las IRFs se leen iterando la solución (x_{t+1}=G x_t, y_t=F x_t)
# desde un impulso unitario en el estado exógeno; la descomposición de la
# varianza condicional se arma con las sumas acumuladas de cuadrados de esas
# IRFs ponderadas por σ².
#
# CALIBRACIÓN trimestral estándar (dada en el .mod del mazo): α=0.33,
# β=0.99, δ=0.025, σ=1 (log-consumo), l_ss=1/3; PTF ρ_a=0.95, σ_a=0.007
# (stderr del .mod); calidad de la inversión ρ_q=0.95; fiscal τ_ss=0.30,
# G/Y=0.20, ρ_τ=ρ_g=0.90. ν (elasticidad de la oferta de ocio) es el
# parámetro del barrido de sensibilidad.
#
# SALVAGUARDA PEDAGÓGICA (Principio del frame de A4): "ν mueve las IRFs pero
# apenas la descomposición de la varianza; σ_q, al revés." Verificado en el
# código: el barrido de ν abre mucho las IRFs (impacto de horas 1.49/0.71/
# 0.12 para ν=.01/.99/10) pero poco la VD; el barrido de σ_q deja las IRFs
# idénticas (a primer orden la IRF no depende de σ_q) y abre mucho la VD.
# ===========================================================================
_RBC_CAL = dict(sigma=1.0, beta=0.99, alpha=0.33, delta=0.025,
                rho_a=0.95, rho_q=0.95, l_ss=1.0 / 3.0)


def _rbc_aq_klein(nu=1.0, rho_a=None, rho_q=None, sigma=None):
    """RBC con choque neutral a_t y no neutral (específico a la inversión) q_t.

    z = [k(−1), a, q, c, l];  n_pre = 3 (capital y los dos AR(1) exógenos son
    predeterminados), n_fwd = 2 (consumo y trabajo, de control). Ecuaciones:
    recurso/transición del capital, AR(1) de a, AR(1) de q, Euler (forward) y
    oferta de trabajo estática. q_ss=1 ⇒ estado estacionario neoclásico
    estándar. Devuelve (KleinSolution, dict de razones de e.e.).
    """
    from puremacro.dsge.klein import klein_solve
    c = _RBC_CAL
    sigma = c["sigma"] if sigma is None else sigma
    beta, alpha, delta, l_ss = c["beta"], c["alpha"], c["delta"], c["l_ss"]
    rho_a = c["rho_a"] if rho_a is None else rho_a
    rho_q = c["rho_q"] if rho_q is None else rho_q
    R = 1.0 / beta - 1.0 + delta          # = α y/k en e.e. (q_ss=1)
    ky = alpha / R                        # k/y
    iy = delta * ky                       # i/y
    cy = 1.0 - iy                         # c/y  (c + i = y)
    phiR = 1.0 - beta * (1.0 - delta)     # peso del retorno en el Euler
    chi = alpha + nu * l_ss / (1.0 - l_ss)  # curvatura de la oferta de trabajo
    A = np.zeros((5, 5)); B = np.zeros((5, 5)); C = np.zeros((5, 2))
    # (0) recurso: (c/y)c + (k/y)k_t −(1−δ)(k/y)k(−1) −(i/y)q −a −αk(−1) −(1−α)l = 0
    A[0, 0] = ky
    B[0, 0] = (1.0 - delta) * ky + alpha; B[0, 1] = 1.0
    B[0, 2] = iy; B[0, 3] = -cy; B[0, 4] = (1.0 - alpha)
    # (1) AR(1) neutral;  (2) AR(1) no neutral
    A[1, 1] = 1.0; B[1, 1] = rho_a; C[1, 0] = 1.0
    A[2, 2] = 1.0; B[2, 2] = rho_q; C[2, 1] = 1.0
    # (3) Euler: σc' −φR a' +φR(1−α)k_t −φR(1−α)l' +(1−δ)β q' = σc + q
    A[3, 0] = phiR * (1.0 - alpha); A[3, 1] = -phiR; A[3, 2] = (1.0 - delta) * beta
    A[3, 3] = sigma; A[3, 4] = -phiR * (1.0 - alpha)
    B[3, 2] = 1.0; B[3, 3] = sigma
    # (4) oferta de trabajo estática: σc + χl − αk(−1) − a = 0
    B[4, 0] = -alpha; B[4, 1] = -1.0; B[4, 3] = sigma; B[4, 4] = chi
    sol = klein_solve(A, B, n_pre=3, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}, ν={nu}); "
                           "revisar la log-linealización del RBC a,q")
    return sol, dict(alpha=alpha, delta=delta, ky=ky, cy=cy, iy=iy,
                     l_ss=l_ss, sigma=sigma)


def _rbc_fiscal_klein(nu=1.0, tau_ss=0.30, gy=0.20, rho_tau=0.90, rho_g=0.90):
    """RBC descentralizado con 4 choques: neutral a, no neutral q, impuesto
    proporcional a la renta τ y gasto público g.

    z = [k(−1), a, q, τ, g, c, l];  n_pre = 5, n_fwd = 2. El impuesto entra
    como cuña (1−τ) en el salario y en el retorno del capital; el gasto entra
    en la restricción de recursos c + i/q + G = y (ψ=0: G no sustituye al
    consumo privado ⇒ un aumento de G opera por efecto riqueza). Balance
    presupuestario periodo a periodo con transferencia de suma fija, de modo
    que la restricción agregada no depende de τ salvo por la distorsión.
    """
    from puremacro.dsge.klein import klein_solve
    c = _RBC_CAL
    sigma, beta, alpha = c["sigma"], c["beta"], c["alpha"]
    delta, l_ss = c["delta"], c["l_ss"]
    rho_a, rho_q = c["rho_a"], c["rho_q"]
    R = 1.0 / beta - 1.0 + delta
    ky = alpha * (1.0 - tau_ss) / R       # k/y con impuesto a la renta del capital
    iy = delta * ky
    cy = 1.0 - gy - iy                    # c + i + G = y
    phiR = 1.0 - beta * (1.0 - delta)
    chi = alpha + nu * l_ss / (1.0 - l_ss)
    itax = 1.0 / (1.0 - tau_ss)
    K, Aa, Q, T, Gg, Cc, Ll = 0, 1, 2, 3, 4, 5, 6
    A = np.zeros((7, 7)); B = np.zeros((7, 7)); C = np.zeros((7, 4))
    # (0) recurso: (c/y)c +(k/y)k_t −(1−δ)(k/y)k(−1) −(i/y)q +(G/y)g −a −αk(−1) −(1−α)l = 0
    A[0, K] = ky
    B[0, K] = (1.0 - delta) * ky + alpha; B[0, Aa] = 1.0; B[0, Q] = iy
    B[0, Gg] = -gy; B[0, Cc] = -cy; B[0, Ll] = (1.0 - alpha)
    # (1)-(4) AR(1) de a, q, τ, g
    A[1, Aa] = 1.0; B[1, Aa] = rho_a; C[1, 0] = 1.0
    A[2, Q] = 1.0; B[2, Q] = rho_q; C[2, 1] = 1.0
    A[3, T] = 1.0; B[3, T] = rho_tau; C[3, 2] = 1.0
    A[4, Gg] = 1.0; B[4, Gg] = rho_g; C[4, 3] = 1.0
    # (5) Euler con impuesto: σc' −φR a' +φR(1−α)k_t −φR(1−α)l' +φR·itax·τ' +(1−δ)β q' = σc + q
    A[5, Cc] = sigma; A[5, Aa] = -phiR; A[5, K] = phiR * (1.0 - alpha)
    A[5, Ll] = -phiR * (1.0 - alpha); A[5, T] = phiR * itax
    A[5, Q] = (1.0 - delta) * beta
    B[5, Q] = 1.0; B[5, Cc] = sigma
    # (6) oferta de trabajo estática con impuesto: σc + χl − αk(−1) − a + itax·τ = 0
    B[6, Cc] = sigma; B[6, Ll] = chi; B[6, K] = -alpha
    B[6, Aa] = -1.0; B[6, T] = itax
    sol = klein_solve(A, B, n_pre=5, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}); "
                           "revisar la log-linealización del RBC fiscal")
    return sol, dict(alpha=alpha, delta=delta, ky=ky, cy=cy, l_ss=l_ss,
                     sigma=sigma, n_pre=5)


def _rbc_irf(sol, ss, impulse_idx, H=100):
    """IRF a una innovación unitaria en el estado exógeno ``impulse_idx``
    (1=a, 2=q, 3=τ, 4=g). Itera x_{t+1}=G x_t, y_t=F x_t; reconstruye el
    producto ỹ = a + α k(−1) + (1−α) l̃. Devuelve dict de arrays (desv. log).
    """
    G, F = sol.G, sol.F
    n_pre = G.shape[0]
    alpha, delta = ss["alpha"], ss["delta"]
    x = np.zeros(n_pre); x[impulse_idx] = 1.0
    Y = np.zeros(H); Cc = np.zeros(H); Ll = np.zeros(H)
    K = np.zeros(H); INV = np.zeros(H)
    for t in range(H):
        kprev, a = x[0], x[1]
        cc, ll = F @ x
        Y[t] = a + alpha * kprev + (1.0 - alpha) * ll
        xn = G @ x
        K[t] = xn[0]
        INV[t] = (xn[0] - (1.0 - delta) * kprev) / delta
        Cc[t] = cc; Ll[t] = ll
        x = xn
    return dict(y=Y, c=Cc, l=Ll, k=K, inv=INV)


def _rbc_vd(sol, ss, shock_idx, sig, H=100):
    """Descomposición de la varianza condicional. ``shock_idx`` lista los
    índices de estado exógeno (1=a,…), ``sig`` sus desviaciones típicas.
    Devuelve dict var → array (H, n_choque) con las participaciones (suman 1).
    Var del error de pronóstico a horizonte h por choque = σ² Σ_{j<h} IRF_j².
    """
    irfs = [_rbc_irf(sol, ss, j, H) for j in shock_idx]
    out = {}
    for var in ("y", "c", "l"):
        num = np.zeros((H, len(shock_idx)))
        for m, (irf, s) in enumerate(zip(irfs, sig)):
            num[:, m] = s ** 2 * np.cumsum(irf[var] ** 2)
        out[var] = num / num.sum(axis=1, keepdims=True)
    return out


# --- estilo compartido de los paneles del RBC ------------------------------
_RBC_TITS3 = ("Producción", "Consumo", "Trabajo")
_RBC_TITS3H = ("Producción", "Consumo", "Horas por persona")
_NU_VALS = (0.01, 0.99, 10.0)
_NU_LABS = (r"$\nu=.01$", r"$\nu=.99$", r"$\nu=10$")
_SQ_MULT = (0.25, 1.0, 1.75)
_SQ_LABS = (r"$\sigma_q=.25\,\bar\sigma_q$", r"$\sigma_q=\bar\sigma_q$",
            r"$\sigma_q=1.75\,\bar\sigma_q$")
_SIG_A = 0.007            # d.e. de la innovación de PTF (stderr del .mod)
_SIG_Q_BASE = 6.0 * _SIG_A  # d.e. base del choque no neutral (q más volátil)




# ranura: ancha  usos: Slides04mav.tex (marco «Funciones de impulso respuesta», RBC base)
def fig_rbc_irf_ll(refresh: bool = False) -> None:
    """B2-1. IRF del RBC base ante un choque neutral a la PTF (sustituye
    IRF_RBC_LL.png). Afirmación del mazo: tras un choque tecnológico las horas
    SUBEN en impacto (sustitución intertemporal del trabajo) — el signo que
    Galí (1999) pone en duda en la transparencia siguiente.

    DIBUJO: una fila de tres paneles a ranura «ancha»; sin título ni nota de
    fuente (van en la lámina). El impacto sobre las horas queda anotado."""
    from matplotlib.ticker import MaxNLocator

    sol, ss = _rbc_aq_klein(nu=1.0)
    r = _rbc_irf(sol, ss, 1, H=100)          # choque a
    if r["l"][0] <= 0:
        raise RuntimeError(f"las horas deberían SUBIR en impacto; salió "
                           f"{r['l'][0]:+.3f} — revisar el signo/calibración")
    hs = np.arange(1, 101)
    series = (100 * r["y"], 100 * r["c"], 100 * r["l"])
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], layout="constrained")
    for ax, s, tit in zip(axes, series, _RBC_TITS3):
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
        ax.plot(hs, s, zorder=3, **S1)
        ax.set_title(tit)
        ax.set_xlabel("Periodos")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("% de desviación")
    v = 100 * r["l"][0]
    axes[2].annotate(menos(f"impacto {v:+.0f}%"), xy=(1, v), xytext=(6, 0),
                     textcoords="offset points", color=NOTA, ha="left",
                     va="center")
    guardar(fig, "fig_rbc_irf_ll.pdf")



# ranura: ancha_baja  usos: Slides02mav.tex (marco «Tras un choque transitorio, todo vuelve al estado estacionario»)
def fig_rbc_irf_transitorio(refresh: bool = False) -> None:
    """Pulso previsto de PTF de 1% durante cuatro trimestres.

    Usa exactamente el modelo, calibración y trayectoria de Slides02: solución
    no lineal de previsión perfecta, no una IRF estocástica reescalada. Cada
    panel muestra desviaciones porcentuales respecto al estado inicial.
    """
    from matplotlib.ticker import MaxNLocator
    from puremacro.dsge import load_mod

    model = load_mod(BASE / "modelos/neoclasico_prevision_perfecta.mod",
                     params={"beta": 0.99, "gamma": 1.75, "delta": 0.025})
    productivity = np.r_[np.full(4, np.log(1.01)), np.zeros(296)]
    innovations = productivity - 0.95 * np.r_[0, productivity[:-1]]
    solution = model.solve_perfect_foresight(periods=300,
                                            shocks=innovations[:, None])
    if (not solution.converged or solution.residual_norm > 1e-7
            or solution.terminal_error > 1e-7):
        raise RuntimeError("El pulso de productividad no satisface las ecuaciones")
    np.testing.assert_allclose(solution.path["a"], productivity, atol=1e-8)
    print(f"  [RBC pulso] residual={solution.residual_norm:.3g}; "
          f"error terminal={solution.terminal_error:.3g}")
    horizon = 40
    quarters = np.arange(1, horizon + 1)
    fig, axes = plt.subplots(1, 4, figsize=LAMINA["ancha_baja"],
                             layout="constrained")
    for ax, var, title in zip(axes, ("y", "c", "k", "l"),
                              ("Producción", "Consumo", "Capital", "Horas")):
        response = 100 * (solution.path[var][:horizon] / model.steady_state[var] - 1)
        if not np.isfinite(response).all():
            raise RuntimeError(f"Respuesta no finita: {var}")
        ax.axvspan(1, 4, color=BANDA, alpha=0.35, linewidth=0)
        ax.axhline(0, color=NOTA, lw=0.7, ls=(0, (1.5, 2.5)), zorder=2)
        ax.plot(quarters, response, zorder=3, **S1)
        ax.set_title(title)
        ax.set_xlabel("Trimestres")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[0].set_ylabel("Desviación (%)")
    guardar(fig, "fig_rbc_irf_transitorio.pdf")



# ranura: ancha  usos: Slides04mav.tex (marco «Análisis de sensibilidad»); Slides02mav.tex la incluye a media columna
def fig_rbc_irf_ll_sensibilidad_nu(refresh: bool = False) -> None:
    """B2-3. IRF ante el choque a la PTF para tres valores de ν (sustituye
    IRF_RBC_LLsensitivity.png). Afirmación: ν —la elasticidad de sustitución
    intertemporal del trabajo— importa MUCHO para las IRFs, sobre todo para
    la respuesta de las horas en impacto.

    DIBUJO: fila de tres paneles a ranura «ancha»; en lugar de leyenda, una
    nota en el panel de horas lee el impacto de cada ν (el arranque de cada
    curva). Sin título ni nota de fuente."""
    from matplotlib.ticker import MaxNLocator

    hs = np.arange(100)
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], layout="constrained")
    impactos = []
    for nu, lab, sty in zip(_NU_VALS, _NU_LABS, (S1, S2, S3)):
        sol, ss = _rbc_aq_klein(nu=nu)
        r = _rbc_irf(sol, ss, 1, H=100)
        impactos.append(r["l"][0])
        for ax, s in zip(axes, (r["y"], r["c"], r["l"])):
            ax.plot(hs, s, label=lab, zorder=3, **sty)
    if not (impactos[0] > impactos[1] > impactos[2]):
        raise RuntimeError(f"la respuesta de las horas debería caer con ν; "
                           f"impactos={np.round(impactos,3)}")
    for ax, tit in zip(axes, _RBC_TITS3H):
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
        ax.set_title(tit); ax.set_xlabel("Trimestres")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("% de desviación")
    # las tres curvas caen en paralelo y no dejan sitio a un nombre junto a
    # cada una: la nota lee los impactos de las horas, que son los arranques
    # de las curvas, y así las identifica
    nota = "impacto\n" + "\n".join(
        f"{lab} → {v:+.2f}%" for lab, v in zip(_NU_LABS, impactos))
    axes[2].annotate(nota, xy=(0.97, 0.94), xycoords="axes fraction",
                     ha="right", va="top", color=NOTA)
    guardar(fig, "fig_rbc_irf_ll_sensibilidad_nu.pdf")



def _irf_nn_panel(fig, axes, sols_styles, shocks=(1, 2), labels=None,
                  legend_ax=None):
    """Rellena una rejilla 2×3 de IRFs: fila 0 = choque neutral (a), fila 1 =
    choque no neutral (q); columnas = y, c, l. ``sols_styles`` es una lista de
    (sol, ss, estilo, etiqueta) que se superponen en cada panel. Los ejes
    comparten x por columna (créense con ``sharex=True``); la fila se nombra
    en el eje y de la primera columna y las unidades (%) van con él."""
    from matplotlib.ticker import MaxNLocator

    hs = np.arange(1, 101)
    row_lab = ("neutral ($a$)\n% de desviación",
               "no neutral ($q$)\n% de desviación")
    for row, sidx in enumerate(shocks):
        for sol, ss, sty, lab in sols_styles:
            r = _rbc_irf(sol, ss, sidx, H=100)
            for col, key in enumerate(("y", "c", "l")):
                axes[row, col].plot(hs, 100 * r[key], label=lab, zorder=3, **sty)
        axes[row, 0].set_ylabel(row_lab[row])
    for col, tit in enumerate(_RBC_TITS3H):
        axes[0, col].set_title(tit)
        axes[1, col].set_xlabel("Periodos")
    for ax in axes.flat:
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))



# ranura: completa  usos: Slides04mav.tex (marco «Funciones de impulso respuesta», a y q)
def fig_rbc_irf_ll_nn(refresh: bool = False) -> None:
    """B2-4. IRF del RBC con choque neutral y no neutral (sustituye
    IRF_RBC_LL_NN.png). Fila 1: choque a la PTF. Fila 2: choque q a la calidad
    de la inversión — el consumo CAE en impacto (se sustituye hacia inversión,
    más barata) y luego se abomba; las horas suben.

    DIBUJO: rejilla 2×3 a ranura «completa» (la lámina no lleva texto); el
    impacto del consumo ante q queda anotado. Sin título ni nota de fuente."""
    sol, ss = _rbc_aq_klein(nu=1.0)
    rq = _rbc_irf(sol, ss, 2, H=100)
    if rq["c"][0] >= 0:
        raise RuntimeError(f"el consumo debería CAER en impacto ante q; salió "
                           f"{rq['c'][0]:+.3f}")
    fig, axes = plt.subplots(2, 3, figsize=LAMINA["completa"], sharex=True,
                             layout="constrained")
    _irf_nn_panel(fig, axes, [(sol, ss, S1, None)])
    v = 100 * rq["c"][0]
    axes[1, 1].annotate(menos(f"impacto {v:+.0f}%"), xy=(1, v), xytext=(9, 3),
                        textcoords="offset points", color=NOTA, ha="left",
                        va="center")
    guardar(fig, "fig_rbc_irf_ll_nn.pdf")



# ranura: completa  usos: Slides04mav.tex (marcos «Sensibilidad a ν: las IRFs se desplazan» y apéndice «sensibilidad a ν — IRF»)
def fig_rbc_irf_nn_sensibilidad_nu(refresh: bool = False) -> None:
    """B2-5. IRF (neutral y no neutral) para tres ν (sustituye
    IRF_RBC_NN_LLsensitivity.png). El efecto de ν sobre las IRFs es GRANDE —
    la mitad izquierda del Principio del mazo.

    DIBUJO: rejilla 2×3 a ranura «completa»; en lugar de leyenda, una nota
    en el panel de horas lee el impacto de cada ν (el arranque de cada
    curva). Sin título ni nota de fuente."""
    sols = [(*_rbc_aq_klein(nu=nu), sty, lab)
            for nu, lab, sty in zip(_NU_VALS, _NU_LABS, (S1, S2, S3))]
    fig, axes = plt.subplots(2, 3, figsize=LAMINA["completa"], sharex=True,
                             layout="constrained")
    _irf_nn_panel(fig, axes, sols)
    # a este tamaño no cabe un nombre junto a cada curva (caen en paralelo):
    # la nota lee los impactos de las horas, que son los arranques de las
    # tres curvas, y así las identifica
    imp = [100 * _rbc_irf(sol, ss, 1, H=100)["l"][0] for sol, ss, _, _ in sols]
    nota = "impacto\n" + "\n".join(
        f"{lab} → {v:+.0f}%" for lab, v in zip(_NU_LABS, imp))
    axes[0, 2].annotate(nota, xy=(0.97, 0.94), xycoords="axes fraction",
                        ha="right", va="top", color=NOTA)
    guardar(fig, "fig_rbc_irf_nn_sensibilidad_nu.pdf")



# ranura: completa  usos: Slides04mav.tex (apéndice «sensibilidad a σ_q — funciones de impulso respuesta»)
def fig_rbc_irf_nn_sensibilidad_sigma(refresh: bool = False) -> None:
    """B2-6. IRF (neutral y no neutral) para tres σ_q (sustituye
    IRF_RBC_NN_LLsensitivity_sigma.png). A PRIMER ORDEN la IRF ante una
    innovación unitaria NO depende de σ_q: las tres curvas COINCIDEN. Es la
    mitad derecha del Principio: σ_q apenas mueve las IRFs.

    DIBUJO: rejilla 2×3 a ranura «completa»; como las curvas se superponen,
    una nota en el panel de horas nombra los tres σ_q en lugar de la
    leyenda. Sin título ni nota de fuente."""
    sol, ss = _rbc_aq_klein(nu=1.0)
    # A primer orden la IRF a innovación unitaria es idéntica para todo σ_q;
    # se superponen las tres para mostrar que coinciden.
    sols = [(sol, ss, sty, lab)
            for sty, lab in zip((S1, S2, S3), _SQ_LABS)]
    fig, axes = plt.subplots(2, 3, figsize=LAMINA["completa"], sharex=True,
                             layout="constrained")
    _irf_nn_panel(fig, axes, sols)
    axes[0, 2].annotate(r"$\sigma_q=.25\,\bar\sigma_q$, $\bar\sigma_q$"
                        "\n" r"y $1.75\,\bar\sigma_q$: las tres"
                        "\nIRFs coinciden",
                        xy=(0.97, 0.93), xycoords="axes fraction",
                        ha="right", va="top", color=NOTA)
    guardar(fig, "fig_rbc_irf_nn_sensibilidad_sigma.pdf")



def _vd_barras(ax, hs_sel, shares, etiquetas, grises, hatches, titulo,
               nombrar=False):
    """Barras apiladas grises + hatching de una VD (participaciones que suman
    1) en horizontes seleccionados. ``shares`` es (n_h, n_choque). Con
    ``nombrar`` escribe el nombre de cada choque a la derecha de la última
    barra, a la altura de su segmento (sustituye a la leyenda; úsese en el
    último panel de la fila)."""
    x = np.arange(len(hs_sel)); ancho = 0.66
    base = np.zeros(len(hs_sel))
    centros = []
    for m, (et, g, h) in enumerate(zip(etiquetas, grises, hatches)):
        ax.bar(x, 100 * shares[:, m], ancho, bottom=100 * base, color=g,
               hatch=h, label=et, edgecolor=FONDO, linewidth=1.1)
        centros.append(100 * (base[-1] + shares[-1, m] / 2))
        base = base + shares[:, m]
    ax.set_xticks(x, [f"{h}" for h in hs_sel])
    ax.set_ylim(0, 100); ax.set_xlabel("Horizonte (periodos)")
    if titulo:
        ax.set_title(titulo)
    ax.grid(axis="x", visible=False)
    if not nombrar:
        return
    # nombres a la derecha de la última barra, separados al menos una línea
    fig = ax.figure
    fig.canvas.draw()
    alto_in = ax.get_position().height * fig.get_size_inches()[1]
    sep = 100 * 1.2 * plt.rcParams["font.size"] / 72.0 / alto_in
    ys = np.array(centros, dtype=float)
    orden = np.argsort(ys)
    for _ in range(50):
        movido = False
        for i, j in zip(orden[:-1], orden[1:]):
            if ys[j] - ys[i] < sep:
                d = (sep - (ys[j] - ys[i])) / 2.0
                ys[i] -= d; ys[j] += d; movido = True
        if not movido:
            break
    ys = np.clip(ys, sep / 2.0, 100 - sep / 2.0)
    for y, nombre in zip(ys, etiquetas):
        ax.annotate(nombre, xy=(x[-1] + ancho / 2.0, y), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center",
                    color=TEXTO, annotation_clip=False)



# ranura: ancha  usos: Slides04mav.tex (marco «Descomposición de la varianza»); Slides02mav.tex la incluye a media columna
def fig_rbc_vd_ll_nn(refresh: bool = False) -> None:
    """B2-7. Descomposición de la varianza del RBC neutral + no neutral
    (sustituye VD_RBC_LL_NN.png). Con q más volátil que la PTF (σ_q=6σ_a,
    ρ_q=0.95, en el espíritu de Greenwood et al. 2000), el choque no neutral
    explica la MAYOR parte de la varianza del producto y el consumo.

    DIBUJO: fila de tres paneles de barras apiladas a ranura «ancha», eje y
    compartido; los dos choques se nombran junto a la última barra del
    tercer panel, sin leyenda. Sin título ni nota de fuente."""
    sol, ss = _rbc_aq_klein(nu=1.0)
    vd = _rbc_vd(sol, ss, (1, 2), (_SIG_A, _SIG_Q_BASE), H=100)
    hs_sel = [1, 4, 8, 20, 40, 100]
    idx = [h - 1 for h in hs_sel]
    if not vd["y"][-1, 1] > 0.6:
        raise RuntimeError("el choque no neutral debería dominar el producto; "
                           f"salió {vd['y'][-1,1]:.2f}")
    grises = (BARRA_GRIS[2], BARRA_GRIS[0]); hatches = (BARRA_HATCH[2], BARRA_HATCH[0])
    etiquetas = ("neutral ($a$)", "no neutral ($q$)")
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharey=True,
                             layout="constrained")
    for k, (ax, key, tit) in enumerate(zip(axes, ("y", "c", "l"), _RBC_TITS3)):
        sh = vd[key][idx][:, [0, 1]]
        _vd_barras(ax, hs_sel, sh, etiquetas, grises, hatches, tit,
                   nombrar=(k == len(axes) - 1))
    axes[0].set_ylabel("% de la varianza")
    guardar(fig, "fig_rbc_vd_ll_nn.pdf")



# ranura: ancha  usos: Slides04mav.tex (apéndice «sensibilidad a ν — descomposición de la varianza»)
def fig_rbc_vd_nn_sensibilidad_nu(refresh: bool = False) -> None:
    """B2-8. Sensibilidad de la VD a ν (sustituye VD_RBC_LL_NN_sensitivity.png).
    La participación del choque no neutral apenas cambia con ν: el efecto de
    ν sobre la VD es MODESTO — la mitad izquierda del Principio.

    DIBUJO: fila de tres paneles a ranura «ancha»; en lugar de leyenda, una
    nota en el panel de producción lee la participación a 40 periodos para
    cada ν (identifica las curvas y muestra el efecto modesto). Sin título
    ni nota de fuente."""
    from matplotlib.ticker import MaxNLocator

    hs = np.arange(1, 101)
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharey=True,
                             layout="constrained")
    spreads = {"y": [], "c": [], "l": []}
    for nu, lab, sty in zip(_NU_VALS, _NU_LABS, (S1, S2, S3)):
        sol, ss = _rbc_aq_klein(nu=nu)
        vd = _rbc_vd(sol, ss, (1, 2), (_SIG_A, _SIG_Q_BASE), H=100)
        for ax, key in zip(axes, ("y", "c", "l")):
            ax.plot(hs, vd[key][:, 1], label=lab, zorder=3, **sty)
            spreads[key].append(vd[key][39, 1])
    if (max(spreads["y"]) - min(spreads["y"])) > 0.30:
        raise RuntimeError("el efecto de ν sobre la VD debería ser MODESTO; "
                           f"spread producto={max(spreads['y'])-min(spreads['y']):.2f}")
    for ax, tit in zip(axes, _RBC_TITS3):
        ax.set_ylim(0, 1.06); ax.set_title(tit)
        ax.set_xlabel("Periodos")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("Participación de $q$")
    # la curva de ν=.99 va encajonada entre las otras dos y no admite un
    # nombre al lado: la nota lee la participación a 40 periodos de cada ν
    # (el orden de las curvas) y de paso muestra lo modesto del efecto
    nota = "a 40 periodos:\n" + "\n".join(
        f"{lab} → {100 * v:.0f}%" for lab, v in zip(_NU_LABS, spreads["y"]))
    axes[0].annotate(nota, xy=(0.96, 0.06), xycoords="axes fraction",
                     ha="right", va="bottom", color=NOTA)
    guardar(fig, "fig_rbc_vd_nn_sensibilidad_nu.pdf")



# ranura: ancha  usos: Slides04mav.tex (marco «Sensibilidad a σ_q: cambia la descomposición de la varianza» y apéndice)
def fig_rbc_vd_nn_sensibilidad_sigma(refresh: bool = False) -> None:
    """B2-9. Sensibilidad de la VD a σ_q (sustituye
    VD_RBC_LL_NN_sensitivity_sigma.png). La participación del choque no
    neutral cambia MUCHO con σ_q (crece monótonamente con σ_q): la mitad
    derecha del Principio.

    DIBUJO: fila de tres paneles a ranura «ancha»; los tres σ_q se nombran
    junto a sus curvas en el panel de producción, sin leyenda. Sin título ni
    nota de fuente."""
    from matplotlib.ticker import MaxNLocator

    hs = np.arange(1, 101)
    sol, ss = _rbc_aq_klein(nu=1.0)
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharey=True,
                             layout="constrained")
    sy = []
    for mult, lab, sty in zip(_SQ_MULT, _SQ_LABS, (S1, S2, S3)):
        vd = _rbc_vd(sol, ss, (1, 2), (_SIG_A, mult * _SIG_Q_BASE), H=100)
        for ax, key in zip(axes, ("y", "c", "l")):
            ax.plot(hs, vd[key][:, 1], label=lab, zorder=3, **sty)
        sy.append(vd["y"][39, 1])
    if not (sy[0] < sy[1] < sy[2] and (sy[2] - sy[0]) > 0.3):
        raise RuntimeError("σ_q debería mover MUCHO y monótonamente la VD; "
                           f"producto={np.round(sy,3)}")
    for ax, tit in zip(axes, _RBC_TITS3):
        ax.set_ylim(0, 1.06); ax.set_title(tit)
        ax.set_xlabel("Periodos")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("Participación de $q$")
    lineas = [l for l in axes[0].get_lines()
              if not str(l.get_label()).startswith("_")]
    _nombrar_linea(axes[0], lineas[0], 60)
    _nombrar_linea(axes[0], lineas[1], 60, arriba=False)
    _nombrar_linea(axes[0], lineas[2], 60)
    guardar(fig, "fig_rbc_vd_nn_sensibilidad_sigma.pdf")



# ranura: ancha  usos: Slides04mav.tex (apéndice «las IRFs con cuatro choques»)
def fig_rbc_irf_multiple_shocks(refresh: bool = False) -> None:
    """B2-10. IRF del RBC fiscal ante los cuatro choques (sustituye
    IRF_RBC_NN_multiple_shocks.png). Paneles: neutral (a), no neutral (q),
    impuestos (τ), gasto (g); en cada uno, producto, consumo y horas
    superpuestos. Un alza de impuestos contrae producto, consumo y horas; un
    alza del gasto sube producto y horas (efecto riqueza) y desplaza al
    consumo.

    DIBUJO: la rejilla 4×3 original es ilegible a tamaño de lámina, así que
    se dibuja una fila de cuatro paneles (uno por choque) a ranura «ancha»,
    con las tres variables nombradas junto a sus curvas en el primer panel
    (el guion las identifica en los demás). Sin título ni nota de fuente."""
    from matplotlib.ticker import MaxNLocator

    sol, ss = _rbc_fiscal_klein(nu=1.0)
    hs = np.arange(1, 101)
    filas = [(1, "Neutral ($a$)"), (2, "No neutral ($q$)"),
             (3, r"Impuestos ($\tau$)"), (4, "Gasto ($g$)")]
    irfs = {sidx: _rbc_irf(sol, ss, sidx, H=100) for sidx, _ in filas}
    if not (irfs[3]["y"][0] < 0 and irfs[4]["l"][0] > 0 and irfs[4]["c"][0] < 0):
        raise RuntimeError("signos fiscales inesperados: τ debe contraer el "
                           "producto y g subir horas / bajar consumo")
    nombres = {"y": "producto", "c": "consumo", "l": "horas"}
    fig, axes = plt.subplots(1, 4, figsize=LAMINA["ancha"], layout="constrained")
    for ax, (sidx, tit) in zip(axes, filas):
        r = irfs[sidx]
        ax.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
        for key, sty in zip(("y", "c", "l"), (S1, S2, S3)):
            ax.plot(hs, 100 * r[key], label=nombres[key], zorder=3, **sty)
        ax.set_title(tit)
        ax.set_xlabel("Periodos")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("% de desviación")
    # nombres una sola vez, en el primer panel (el guion identifica la
    # variable en los demás): consumo encima, producto debajo, horas encima
    ly, lc, ll = [l for l in axes[0].get_lines()
                  if not str(l.get_label()).startswith("_")]
    # «producto» se ancla al FINAL de su curva: alineado a la derecha en 58
    # se extendía hasta el periodo ~0 y su halo tapaba el sobreimpulso de
    # las horas (periodos 8–20), que es lo que enseña el panel.
    # Un respiro abajo en el primer panel: «horas» se rotula bajo su valle y
    # sin él el texto se apoyaría en la espina del eje x.
    y0, y1 = axes[0].get_ylim()
    axes[0].set_ylim(y0 - 0.12 * (y1 - y0), y1)
    # «horas» va BAJO su propio valle (donde nada más pasa) y «producto» al
    # final de su curva: a 8,5 pt cada palabra ocupa media anchura del panel,
    # así que en la misma banda horizontal se pisaban entre sí.
    _nombrar_linea(axes[0], lc, 52, ha="left")
    _nombrar_linea(axes[0], ly, 95, arriba=False, ha="right")
    _nombrar_linea(axes[0], ll, 32, arriba=False)

    guardar(fig, "fig_rbc_irf_multiple_shocks.pdf")



# ranura: ancha  usos: Slides04mav.tex (marco «La VD con cuatro choques: ilustrativa, no estimada»); Slides02mav.tex la incluye a media columna
def fig_rbc_vd_multiple_shocks(refresh: bool = False) -> None:
    """B2-11. Descomposición de la varianza del RBC fiscal (sustituye
    VD_RBC_LL_NN_multiple_shocks.png). Tamaños de choque ilustrativos: el
    choque neutral explica el grueso del producto y el consumo; las horas se
    reparten más (el no neutral el mayor peso, con impuestos y gasto
    contribuyendo).

    DIBUJO: fila de tres paneles de barras apiladas a ranura «ancha», eje y
    compartido; los cuatro choques se nombran junto a la última barra del
    tercer panel, sin leyenda. Sin título ni nota de fuente."""
    sol, ss = _rbc_fiscal_klein(nu=1.0)
    sig = (0.010, 0.010, 0.0022, 0.028)      # a, q, τ, g (ilustrativos)
    vd = _rbc_vd(sol, ss, (1, 2, 3, 4), sig, H=100)
    hs_sel = [1, 4, 8, 20, 40, 100]
    idx = [h - 1 for h in hs_sel]
    if not (vd["y"][-1, 0] > 0.6 and vd["y"][-1, 0] > vd["y"][-1, 1]):
        raise RuntimeError("el choque neutral debería dominar el producto; "
                           f"salió neutral={vd['y'][-1,0]:.2f}")
    grises = tuple(BARRA_GRIS[:4])
    hatches = tuple(BARRA_HATCH[:4])
    etiquetas = ("neutral ($a$)", "no neutral ($q$)", r"impuestos ($\tau$)",
                 "gasto ($g$)")
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharey=True,
                             layout="constrained")
    for k, (ax, key, tit) in enumerate(zip(axes, ("y", "c", "l"), _RBC_TITS3)):
        _vd_barras(ax, hs_sel, vd[key][idx], etiquetas, grises, hatches, tit,
                   nombrar=(k == len(axes) - 1))
    axes[0].set_ylabel("% de la varianza")
    guardar(fig, "fig_rbc_vd_multiple_shocks.pdf")



# ===========================================================================
# Tanda 7 — MECANISMOS DE TRANSMISIÓN COMPETITIVOS DEL MAZO B1 (Klein QZ)
# ===========================================================================
# Cada figura reproduce en B&N vectorial una IRF que hoy es una captura
# raster (MATLAB/Dynare) del mazo Slides07mav.tex: costos de ajuste del
# capital (CostesAjusteIRF.png), costos de ajuste de la inversión
# (CostesAjusteInversionIRF.png), uso variable del capital (VariableUseIRF.png),
# trabajo indivisible (IndivisibleLaborIRF.png) y utilidad no separable
# (NonSeparableUtilityIRF.png).
#
# VÍA DE SOLUCIÓN (todas): cada variante es un RBC modificado que log-linealizo
# a mano en torno a su estado estacionario neoclásico y resuelvo con el método
# QZ de Klein (2000), ``puremacro.dsge.klein.klein_solve`` — sin Dynare. La IRF
# ante el choque neutral de PTF a_t (AR(1), ρ_a=0.95) se lee iterando la
# solución x_{t+1}=G x_t, y_t=F x_t desde un impulso de +1 d.e. (σ_a=0.007) en
# a_t. Convenios de las series derivadas (desviaciones log salvo r):
#   Y = a + α k(−1) + (1−α) l  ;  w = Y − l (producto marginal del trabajo).
#   La tasa r se define según el modelo (declarado en cada fuente): en los
#   modelos con q de Tobin (costos de ajuste) es la tasa real de interés del
#   Euler de consumo, r_t = (1/β)(ĉ_{t+1}−ĉ_t), que PUEDE volverse negativa; en
#   los demás es el rendimiento neto del capital r_t = R(Ŷ_t − k̂_{t−1}[ − û_t]).
#
# SALVAGUARDA PEDAGÓGICA: cada figura conserva la afirmación cualitativa que el
# mazo enseña; se verifica NUMÉRICAMENTE al construirla (los ``raise`` abajo) y
# se contrastó contra el PNG original (formas y órdenes de magnitud):
#   · ajuste del capital  ⇒ amortigua la inversión en impacto, eleva la q de
#     Tobin (positiva y decreciente) y traslada respuesta al consumo; SIN joroba.
#   · ajuste de la inversión ⇒ respuesta JOROBADA de la inversión (pico diferido)
#     y r negativa en impacto (el consumo salta y luego cae).
#   · uso variable ⇒ cuanto más barato variar la utilización (φ₂ bajo), mayor la
#     respuesta de u y mayor la amplificación de Y, N, I.
#   · trabajo indivisible ⇒ (Frisch→∞) ~duplica la respuesta de las horas.
#   · utilidad no separable ⇒ mayor σ amortigua el impacto pero da más
#     persistencia (las IRFs de N se cruzan); σ=1 recupera el RBC log-log.
# ===========================================================================
_B1_CAL = dict(beta=0.99, alpha=0.33, delta=0.025, l_ss=1.0 / 3.0, rho_a=0.95)
_B1_SIG_A = 0.007          # impulso de +1 d.e. de la innovación de PTF


def _b1_base():
    """Razones de estado estacionario neoclásico compartidas por las cinco
    variantes (q_ss=1, δ constante en el e.e.): R=αY/K, k/y, i/y, c/y, φR."""
    c = _B1_CAL
    beta, alpha, delta = c["beta"], c["alpha"], c["delta"]
    R = 1.0 / beta - 1.0 + delta      # = α y/k en el e.e.
    ky = alpha / R
    iy = delta * ky
    cy = 1.0 - iy
    phiR = 1.0 - beta * (1.0 - delta)  # = βR, peso del retorno en el Euler
    return dict(beta=beta, alpha=alpha, delta=delta, l_ss=c["l_ss"],
                rho_a=c["rho_a"], R=R, ky=ky, iy=iy, cy=cy, phiR=phiR)


def _b1_chi(nu):
    b = _b1_base()
    return b["alpha"] + nu * b["l_ss"] / (1.0 - b["l_ss"])


# --- helpers de solución (una por variante) --------------------------------
def _b1_rbc_labor_klein(nu):
    """RBC estándar (utilidad log c + μ(1−l)^{1−ν}/(1−ν)); ν gobierna la
    elasticidad de Frisch. z=[k(−1), a, c, l]; n_pre=2, n_fwd=2. El trabajo
    indivisible de Hansen/Rogerson es el límite Frisch→∞ (desutilidad LINEAL en
    horas ⇒ ν→0 ⇒ χ→α); se aproxima con ν=0.01 porque χ=α EXACTO es una
    singularidad de selección de raíces del QZ (el bloque de autovalores
    infinitos se desalinea)."""
    from puremacro.dsge.klein import klein_solve
    b = _b1_base()
    alpha, phiR, ky, cy, rho_a = b["alpha"], b["phiR"], b["ky"], b["cy"], b["rho_a"]
    chi = _b1_chi(nu)
    K, Aa, Cc, Ll = 0, 1, 2, 3
    A = np.zeros((4, 4)); B = np.zeros((4, 4)); C = np.zeros((4, 1))
    A[0, K] = ky
    B[0, K] = (1.0 - b["delta"]) * ky + alpha
    B[0, Aa] = 1.0; B[0, Ll] = 1.0 - alpha; B[0, Cc] = -cy
    A[1, Aa] = 1.0; B[1, Aa] = rho_a; C[1, 0] = 1.0
    A[2, Cc] = -1.0; A[2, Aa] = phiR; A[2, K] = -phiR * (1.0 - alpha)
    A[2, Ll] = phiR * (1.0 - alpha); B[2, Cc] = -1.0
    B[3, Ll] = chi; B[3, Aa] = -1.0; B[3, K] = -alpha; B[3, Cc] = 1.0
    sol = klein_solve(A, B, n_pre=2, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}, ν={nu}) "
                           "en el RBC de trabajo (in)divisible")
    return sol, b


def _b1_nonsep_klein(sigma, eps=1.0):
    """RBC con utilidad NO separable de King–Plosser–Rebelo
    u=(1−σ)^{−1}[c^{1−σ}exp((1−σ)μ(1−l)^{1−ε}/(1−ε))−1]. La MRS es
    μ(1−l)^{−ε}c (no depende de σ ⇒ la oferta estática es la del log-log con
    curvatura ε); la NO separabilidad entra por la utilidad marginal del
    consumo, û_c=−σĉ−(1−σ)ζ l̂ con ζ=(1−α)(y/c). ε=1 (ocio log) fijo; σ es el
    barrido. z=[k(−1), a, c, l]; n_pre=2, n_fwd=2. σ=1 ⇒ RBC log-log."""
    from puremacro.dsge.klein import klein_solve
    b = _b1_base()
    alpha, phiR, ky, cy, rho_a = b["alpha"], b["phiR"], b["ky"], b["cy"], b["rho_a"]
    chi = alpha + eps * b["l_ss"] / (1.0 - b["l_ss"])
    zeta = (1.0 - alpha) / cy          # (1−α) y/c
    K, Aa, Cc, Ll = 0, 1, 2, 3
    A = np.zeros((4, 4)); B = np.zeros((4, 4)); C = np.zeros((4, 1))
    A[0, K] = ky
    B[0, K] = (1.0 - b["delta"]) * ky + alpha
    B[0, Aa] = 1.0; B[0, Ll] = 1.0 - alpha; B[0, Cc] = -cy
    A[1, Aa] = 1.0; B[1, Aa] = rho_a; C[1, 0] = 1.0
    # Euler: û_c,t = E[û_c,t+1 + φR(a'−(1−α)k'+(1−α)l')], û_c=−σc−(1−σ)ζ l
    A[2, Cc] = -sigma; A[2, Ll] = -(1.0 - sigma) * zeta + phiR * (1.0 - alpha)
    A[2, Aa] = phiR; A[2, K] = -phiR * (1.0 - alpha)
    B[2, Cc] = -sigma; B[2, Ll] = -(1.0 - sigma) * zeta
    B[3, Ll] = chi; B[3, Aa] = -1.0; B[3, K] = -alpha; B[3, Cc] = 1.0
    sol = klein_solve(A, B, n_pre=2, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}, σ={sigma}) "
                           "en el RBC de utilidad no separable")
    return sol, dict(**b, zeta=zeta, sigma=sigma)


def _b1_capital_adj_klein(phi):
    """RBC con costos de ajuste convexos del ACERVO de capital (φ/2)(i/k(−1)
    −δ)²k(−1) en la ley de acumulación (frame 'Costos de ajuste del capital').
    Introduce la q de Tobin: q̂=φδ(î−k̂(−1)). z=[k(−1),a,c,l,i,q]; n_pre=2,
    n_fwd=4. φ=0 ⇒ RBC estándar (q≡1)."""
    from puremacro.dsge.klein import klein_solve
    b = _b1_base()
    alpha, delta, phiR = b["alpha"], b["delta"], b["phiR"]
    beta, cy, iy, rho_a = b["beta"], b["cy"], b["iy"], b["rho_a"]
    chi = _b1_chi(1.0)
    K, Aa, Cc, Ll, Iv, Qq = range(6)
    A = np.zeros((6, 6)); B = np.zeros((6, 6)); C = np.zeros((6, 1))
    A[0, K] = 1.0; B[0, K] = 1.0 - delta; B[0, Iv] = delta           # acumulación
    A[1, Aa] = 1.0; B[1, Aa] = rho_a; C[1, 0] = 1.0                  # AR(1) a
    bpd = beta * phi * delta ** 2
    A[2, Cc] = -1.0; A[2, Aa] = phiR; A[2, Ll] = phiR * (1.0 - alpha)
    A[2, K] = -phiR * (1.0 - alpha) - bpd; A[2, Qq] = 1.0 - phiR; A[2, Iv] = bpd
    B[2, Qq] = 1.0; B[2, Cc] = -1.0                                  # Euler + q
    B[3, Cc] = cy; B[3, Iv] = iy; B[3, Aa] = -1.0
    B[3, K] = -alpha; B[3, Ll] = -(1.0 - alpha)                     # recurso
    B[4, Ll] = chi; B[4, Aa] = -1.0; B[4, K] = -alpha; B[4, Cc] = 1.0  # oferta l
    B[5, Qq] = 1.0; B[5, Iv] = -phi * delta; B[5, K] = phi * delta   # def. de q
    sol = klein_solve(A, B, n_pre=2, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}, φ={phi}) "
                           "en el RBC con costos de ajuste del capital")
    return sol, b


def _b1_invest_adj_klein(phi):
    """RBC con costos de ajuste de la INVERSIÓN (φ/2)(i_t/i_{t−1}−1)²i_t (frame
    'Costos de ajuste de la inversión'; especificación de Justiniano–Primiceri
    –Tambalotti). La inversión rezagada es un estado y aparece i_{t+1} en la
    FOC de la inversión, q̂=φ[(î−î(−1))−β(Eî'−î)]. z=[k(−1),a,i(−1),c,q,i,l];
    n_pre=3, n_fwd=4. φ=0 ⇒ RBC estándar."""
    from puremacro.dsge.klein import klein_solve
    b = _b1_base()
    alpha, delta, phiR = b["alpha"], b["delta"], b["phiR"]
    beta, cy, iy, rho_a = b["beta"], b["cy"], b["iy"], b["rho_a"]
    chi = _b1_chi(1.0)
    K, Aa, Il, Cc, Qq, Iv, Ll = range(7)
    A = np.zeros((7, 7)); B = np.zeros((7, 7)); C = np.zeros((7, 1))
    A[0, K] = 1.0; B[0, K] = 1.0 - delta; B[0, Iv] = delta           # acumulación
    A[1, Aa] = 1.0; B[1, Aa] = rho_a; C[1, 0] = 1.0                  # AR(1) a
    A[2, Il] = 1.0; B[2, Iv] = 1.0                                   # i(−1)' = i_t
    B[3, Cc] = cy; B[3, Iv] = iy; B[3, Aa] = -1.0
    B[3, K] = -alpha; B[3, Ll] = -(1.0 - alpha)                     # recurso
    B[4, Ll] = chi; B[4, Aa] = -1.0; B[4, K] = -alpha; B[4, Cc] = 1.0  # oferta l
    A[5, Iv] = beta * phi; B[5, Qq] = -1.0
    B[5, Iv] = phi * (1.0 + beta); B[5, Il] = -phi                   # FOC inversión
    A[6, Cc] = -1.0; A[6, Aa] = phiR; A[6, K] = -phiR * (1.0 - alpha)
    A[6, Ll] = phiR * (1.0 - alpha); A[6, Qq] = 1.0 - phiR
    B[6, Qq] = 1.0; B[6, Cc] = -1.0                                  # Euler del capital
    sol = klein_solve(A, B, n_pre=3, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}, φ={phi}) "
                           "en el RBC con costos de ajuste de la inversión")
    return sol, b


def _b1_varutil_klein(phi2):
    """RBC con USO VARIABLE del capital: servicios u·k(−1), depreciación
    convexa δ(u)=δ₀+φ₁(u−1)+(φ₂/2)(u−1)² (frame 'Uso variable del capital').
    φ₁=R=δ'(1) por la FOC de u en el e.e.; un φ₂ menor abarata variar la
    utilización. z=[k(−1),a,c,l,u]; n_pre=2, n_fwd=3. φ₂→∞ ⇒ u fijo (RBC)."""
    from puremacro.dsge.klein import klein_solve
    b = _b1_base()
    alpha, delta, phiR = b["alpha"], b["delta"], b["phiR"]
    ky, cy, rho_a, R = b["ky"], b["cy"], b["rho_a"], b["R"]
    chi = _b1_chi(1.0)
    phi1 = R                                   # δ'(1) = α y/k = R
    K, Aa, Cc, Ll, Uu = range(5)
    A = np.zeros((5, 5)); B = np.zeros((5, 5)); C = np.zeros((5, 1))
    A[0, K] = ky                               # acumulación (u se cancela: α=kyφ₁)
    B[0, K] = alpha + ky * (1.0 - delta)
    B[0, Aa] = 1.0; B[0, Ll] = 1.0 - alpha; B[0, Cc] = -cy
    A[1, Aa] = 1.0; B[1, Aa] = rho_a; C[1, 0] = 1.0
    A[2, Cc] = -1.0; A[2, Aa] = phiR; A[2, Uu] = phiR * (alpha - 1.0)
    A[2, K] = -phiR * (1.0 - alpha); A[2, Ll] = phiR * (1.0 - alpha)
    B[2, Cc] = -1.0                            # Euler: la depreciación resta R·û′ al retorno
    B[3, Ll] = chi; B[3, Aa] = -1.0; B[3, Uu] = -alpha
    B[3, K] = -alpha; B[3, Cc] = 1.0           # oferta de trabajo
    B[4, Uu] = phi1 * (1.0 - alpha) + phi2; B[4, Aa] = -phi1
    B[4, K] = phi1 * (1.0 - alpha); B[4, Ll] = -phi1 * (1.0 - alpha)  # FOC de u
    sol = klein_solve(A, B, n_pre=2, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no dio solución única (eu={sol.eu}, φ₂={phi2}) "
                           "en el RBC con uso variable del capital")
    return sol, dict(**b, phi1=phi1)


# --- extracción de IRFs (una por variante; H periodos, impulso σ_a a a_t) ---
_B1_H = 41


def _b1_irf_core(sol, b, sigma=1.0, zeta=0.0):
    """IRF de las variantes SIN q ni u (trabajo indivisible, no separable): la
    política es F@x sobre estados [k(−1), a]; controles [c, l]. r = rendimiento
    neto del capital R(Ŷ−k̂(−1))."""
    G, F = sol.G, sol.F
    alpha, R, iy, cy = b["alpha"], b["R"], b["iy"], b["cy"]
    x = np.zeros(G.shape[0]); x[1] = _B1_SIG_A
    H = _B1_H
    o = {k: np.zeros(H) for k in ("a", "y", "c", "l", "i", "w", "r", "k")}
    for t in range(H):
        klag, a = x[0], x[1]
        c, l = F @ x
        y = a + alpha * klag + (1.0 - alpha) * l
        o["a"][t] = a; o["k"][t] = klag; o["y"][t] = y; o["c"][t] = c
        o["l"][t] = l; o["i"][t] = (y - cy * c) / iy; o["w"][t] = y - l
        o["r"][t] = R * (y - klag)
        x = G @ x
    return o


def _b1_irf_varutil(sol, b):
    """IRF del uso variable: controles [c, l, u]. Producto con servicios
    u·k(−1); r = rendimiento neto del capital instalado R(Ŷ−k̂(−1)−û) (la mayor
    utilización paga más depreciación, de ahí el −û)."""
    G, F = sol.G, sol.F
    alpha, R, iy, cy = b["alpha"], b["R"], b["iy"], b["cy"]
    x = np.zeros(G.shape[0]); x[1] = _B1_SIG_A
    H = _B1_H
    o = {k: np.zeros(H) for k in ("a", "y", "c", "l", "i", "w", "r", "u", "k")}
    for t in range(H):
        klag, a = x[0], x[1]
        c, l, u = F @ x
        y = a + alpha * (u + klag) + (1.0 - alpha) * l
        o["a"][t] = a; o["k"][t] = klag; o["y"][t] = y; o["c"][t] = c
        o["l"][t] = l; o["i"][t] = (y - cy * c) / iy; o["w"][t] = y - l
        o["u"][t] = u; o["r"][t] = R * (y - klag - u)
        x = G @ x
    return o


def _b1_irf_q(sol, b, order):
    """IRF de los modelos con q de Tobin (ajuste del capital / de la inversión).
    ``order`` es el orden de los controles que devuelve F. r = tasa real de
    interés del Euler de consumo r_t=(1/β)(ĉ_{t+1}−ĉ_t) (puede ser negativa).
    K se grafica como el acervo que entra al periodo (empieza en 0 y se acumula)."""
    G, F = sol.G, sol.F
    alpha, beta = b["alpha"], b["beta"]
    x = np.zeros(G.shape[0]); x[1] = _B1_SIG_A
    H = _B1_H
    o = {k: np.zeros(H) for k in ("a", "y", "c", "l", "i", "w", "q", "r", "k")}
    cpath = np.zeros(H + 1)
    xs = np.zeros((H + 1, G.shape[0]))
    for t in range(H + 1):
        xs[t] = x
        x = G @ x
    for t in range(H):
        xt = xs[t]
        klag, a = xt[0], xt[1]
        vals = dict(zip(order, F @ xt))
        c, l, inv, q = vals["c"], vals["l"], vals["i"], vals["q"]
        y = a + alpha * klag + (1.0 - alpha) * l
        o["a"][t] = a; o["k"][t] = klag; o["y"][t] = y; o["c"][t] = c
        o["l"][t] = l; o["i"][t] = inv; o["w"][t] = y - l; o["q"][t] = q
        cpath[t] = c
    # consumo un periodo más allá para la r del último punto
    cnext = dict(zip(order, F @ xs[H]))["c"]
    cpath[H] = cnext
    o["r"][:H] = (1.0 / beta) * (cpath[1:H + 1] - cpath[:H])
    return o


#: Título corto de cada panel de ``_b1_grid``: el nombre de la variable y su
#: símbolo, para que el panel se lea sin descifrar la letra (el símbolo solo
#: —«Y», «N», «w»— obligaba a mirar el pie de la lámina).
_B1_TITULOS = {
    "a": "PTF $A$", "y": "Producto $Y$", "c": "Consumo $C$",
    "l": "Horas $N$", "i": "Inversión $I$", "w": "Salario $w$",
    "r": "Tasa $r$ (pp)", "q": "$q$ de Tobin", "k": "Capital $K$",
    "u": "Utilización $u$",
}


def _b1_grid(nombre, paneles, curvas, *, ncols, figsize="completa",

             etiquetas=None, nombres=None):
    """Rejilla de paneles IRF en B&N a tamaño de lámina. ``curvas`` = lista de
    (dict_irf, estilo, etiqueta); ``paneles`` = lista de claves de la IRF (el
    título corto de cada panel sale de ``_B1_TITULOS``). Sin leyenda: las
    series se nombran con etiquetas directas en un solo panel, según
    ``etiquetas`` = (clave_del_panel, spec) con ``spec`` como en
    ``_b1_rotular`` (las etiquetas de "fin" quedan fuera del eje: el layout
    restringido les hace sitio dentro del ancho de la ranura). ``nombres``
    renombra etiquetas. Sin título ni nota de fuente: el mensaje y la
    calibración van en la lámina.

    UNIDADES: las IRF llegan en desviaciones log crudas y aquí se dibujan
    ×100, o sea en % de desviación respecto al estado estacionario, con el
    rótulo puesto una sola vez a la izquierda de la figura. Las guardias de
    las funciones que llaman aquí siguen mirando la IRF CRUDA (el ×100 es
    solo de dibujo)."""
    from matplotlib.ticker import MaxNLocator
    hs = np.arange(_B1_H)
    nrows = -(-len(paneles) // ncols)
    if isinstance(figsize, str):
        figsize = LAMINA[figsize]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout="constrained",
                             sharex=True)
    axes = np.atleast_1d(axes).ravel()
    # los anchos de S1..S6 están pensados para el cuaderno (2.0 pt); en la
    # lámina se escalan al ancho del perfil
    escala = plt.rcParams["lines.linewidth"] / 2.0
    por_clave = {}
    for i, clave in enumerate(paneles):
        ax = axes[i]
        por_clave[clave] = ax
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
        for irf, estilo, lab in curvas:
            ax.plot(hs, 100.0 * np.asarray(irf[clave], dtype=float), label=lab,
                    zorder=3, **{**estilo, "linewidth": estilo["linewidth"] * escala})
        ax.set_title(_B1_TITULOS.get(clave, clave))
        ax.set_xticks([0, 20, 40])
        ax.set_xticks([10, 30], minor=True)
        ax.set_xlim(0, _B1_H - 1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    for j in range(len(paneles), len(axes)):
        axes[j].axis("off")
    fig.supxlabel("Trimestres tras el choque", color=TEXTO)
    fig.supylabel("% del e.e. (tasa en pp)", color=TEXTO)
    if etiquetas is not None:
        clave, spec = etiquetas
        _b1_rotular(por_clave[clave], spec, nombres=nombres)
    guardar(fig, nombre)



# ranura: completa  usos: Slides07mav.tex (marco 25, «Costos de ajuste del capital: suavizan la inversión, sin corregir el signo de las horas»)
def fig_b1_capital_adj_cost(refresh: bool = False) -> None:
    """IRF de inversión ante las dos innovaciones de la calibración conjunta."""
    from scripts.momentos_capital_b1 import calibracion_conjunta

    modelo, fijo, _, params = calibracion_conjunta()
    fig, ejes = plt.subplots(1, 2, sharey=True, figsize=LAMINA["ancha_baja"], layout="constrained")
    for ax, choque, titulo in zip(ejes, ["e_a", "e_i"], ["Mejora de productividad", "Equipo más barato"]):
        for m, estilo, nombre in [(modelo, S1, "Uso elegido"), (fijo, S2, "Uso fijo")]:
            ir = 100*m.irf(choque, 16, size=params[choque]).i / m.steady_state.i
            ax.plot(ir.index, ir, **estilo)
            if ax is ejes[0]:
                dy = 5 if m is modelo else -12
                ax.annotate(nombre, (4, ir.iloc[4]), xytext=(2, dy), textcoords="offset points",
                            color=estilo["color"]).set_path_effects(_halo(FONDO))
        ax.set_title(titulo)
        ax.set_xticks([0,4,8,12,16])
        ax.set_xlim(0,16)
        ax.set_ylim(0,2.8)
    ejes[0].set_ylabel("Inversión (% respecto al EE)")
    fig.supxlabel("Trimestres desde el choque", fontsize=plt.rcParams["axes.labelsize"])
    guardar(fig, "fig_b1_capital_adj_cost.pdf")


# ranura: completa  usos: Slides07mav.tex (marco 29, «Costos de ajuste de la inversión: joroba en la inversión; las horas siguen subiendo»)
def fig_b1_investment_adj_cost(refresh: bool = False) -> None:
    """B1-2. Costos de ajuste de la INVERSIÓN (sustituye
    CostesAjusteInversionIRF.png). Afirmación del mazo: penalizar el CAMBIO de
    la inversión (i_t/i_{t−1}) genera una respuesta JOROBADA de la inversión
    (pico diferido) y una tasa de interés negativa en impacto — la especificación
    de Justiniano–Primiceri–Tambalotti. Rejilla 2×4 a ranura «completa»; las
    curvas de φ=2 y φ=4 van casi juntas en todos los paneles, así que φ se
    nombra al final de las curvas de inversión, fuera del eje y con guías."""
    orden = ("c", "q", "i", "l")
    curvas = []
    for phi, est, lab in ((0.0, S1, r"$\phi=0$"), (2.0, S2, r"$\phi=2$"),
                          (4.0, S3, r"$\phi=4$")):
        sol, b = _b1_invest_adj_klein(phi)
        curvas.append((_b1_irf_q(sol, b, orden), est, lab))
    r0, r2, r4 = (c[0] for c in curvas)
    pico2, pico4 = int(np.argmax(r2["i"])), int(np.argmax(r4["i"]))
    if not (pico2 >= 3 and pico4 >= 3 and pico4 >= pico2):
        raise RuntimeError("la inversión debía ser JOROBADA (pico diferido) con "
                           f"φ>0; picos en t={pico2}/{pico4}")
    if not (r2["r"][0] < 0 and r4["r"][0] < 0):
        raise RuntimeError("la tasa de interés debía caer por debajo de 0 en "
                           f"impacto con φ>0; salió {r2['r'][0]:.2e}/{r4['r'][0]:.2e}")
    _b1_grid("fig_b1_investment_adj_cost.pdf",
             ["y", "c", "l", "i", "w", "r", "q", "k"], curvas, ncols=4,
             etiquetas=("i", {r"$\phi=0$": "fin", r"$\phi=2$": "fin",
                              r"$\phi=4$": "fin"}))



# ranura: completa  usos: Slides07mav.tex (marco 19, «Utilización variable: amplifica el producto, pero las horas siguen subiendo en impacto»)
def fig_b1_variable_use(refresh: bool = False) -> None:
    """IRF de PTF para utilización fija y dos curvaturas de la depreciación."""
    sol, b = _b1_rbc_labor_klein(nu=1.0)
    fixed = _b1_irf_core(sol, b)
    fixed["u"] = np.zeros(_B1_H)
    curvas = [(fixed, S1, "Uso fijo")]
    for psi, style, label in [(1.0, S2, r"$\psi_u=1$"), (.33, S3, r"$\psi_u=0.33$")]:
        sol, params = _b1_varutil_klein(b["R"] * psi)
        curvas.append((_b1_irf_varutil(sol, params), style, label))
    _b1_grid("fig_b1_variable_use.pdf", ["y", "l", "u", "c", "i", "w", "r", "k"],
             curvas, ncols=4, etiquetas=("k", {label: "fin" for _, _, label in curvas}))


# ranura: completa  usos: Slides07mav.tex (marco 10, «Trabajo indivisible: amplifica las horas, pero éstas siguen subiendo tras el choque tecnológico»); Slides04mav.tex (marco 28, «La indivisibilidad casi duplica la respuesta de las horas», a .52\textwidth)
def fig_b1_indivisible_labor(refresh: bool = False) -> None:
    """B1-4. Trabajo indivisible vs divisible (sustituye IndivisibleLaborIRF.png).
    Afirmación del mazo (Hansen 1985; Rogerson 1988): la lotería de empleo hace
    la oferta laboral agregada infinitamente elástica (Frisch→∞) y ~duplica la
    respuesta de las horas al choque de PTF frente al caso divisible log-log.
    Rejilla 2×4 a ranura «completa» (se añade el panel de K para llenar la
    fila); las dos ofertas laborales se nombran con etiquetas directas en el
    panel de las horas."""
    sol_ll, b = _b1_rbc_labor_klein(nu=1.0)          # divisible: ocio log
    sol_id, _ = _b1_rbc_labor_klein(nu=0.01)         # indivisible: Frisch→∞
    r_ll = _b1_irf_core(sol_ll, b)
    r_id = _b1_irf_core(sol_id, b)
    ratio = r_id["l"][0] / r_ll["l"][0]
    if not (1.6 < ratio < 2.6):
        raise RuntimeError("el trabajo indivisible debía ~duplicar el impacto de "
                           f"las horas; razón={ratio:.2f} (esperada ≈2)")
    curvas = [(r_ll, S1, "Log-Log (divisible)"),
              (r_id, S2, "Trabajo indivisible")]
    _b1_grid("fig_b1_indivisible_labor.pdf",
             ["a", "y", "l", "c", "i", "w", "r", "k"], curvas, ncols=4,
             etiquetas=("l", {"Trabajo indivisible": (4, "arriba", "left"),
                              "Log-Log (divisible)": (30, "arriba")}),
             nombres={"Log-Log (divisible)": "divisible",
                      "Trabajo indivisible": "indivisible"})



# ranura: completa  usos: Slides07mav.tex (marco 61, «Apéndice: la utilidad no separable modula consumo y horas, pero no cambia el signo de las horas»)
def fig_b1_nonseparable_utility(refresh: bool = False) -> None:
    """B1-5. Utilidad no separable entre consumo y ocio (sustituye
    NonSeparableUtilityIRF.png; King–Plosser–Rebelo 1988). Afirmación del mazo:
    σ regula la intensidad y la persistencia de la respuesta — un σ mayor
    amortigua el impacto de N/Y/I pero lo hace más persistente (las IRFs de N se
    cruzan); σ=1 recupera el RBC log-log. Rejilla 2×3 a ranura «completa»; σ
    se nombra al final de las curvas de horas (donde ya se han cruzado), fuera
    del eje y con guías."""
    curvas = []
    for sig, est, lab in ((1.0, S1, r"$\sigma=1$"), (2.0, S2, r"$\sigma=2$"),
                          (4.0, S3, r"$\sigma=4$")):
        sol, m = _b1_nonsep_klein(sig)
        curvas.append((_b1_irf_core(sol, m, sigma=sig, zeta=m["zeta"]), est, lab))
    r1, r2, r4 = (c[0] for c in curvas)
    if not (r1["l"][0] > r2["l"][0] > r4["l"][0]):
        raise RuntimeError("un σ mayor debía AMORTIGUAR el impacto de las horas; "
                           f"salió {r1['l'][0]:.4f}/{r2['l'][0]:.4f}/{r4['l'][0]:.4f}")
    h = 12
    if not (r4["l"][h] > r1["l"][h]):
        raise RuntimeError("un σ mayor debía dar más PERSISTENCIA (cruce de las "
                           f"IRFs de N); en t={h} salió {r4['l'][h]:.4f} vs "
                           f"{r1['l'][h]:.4f}")
    _b1_grid("fig_b1_nonseparable_utility.pdf",
             ["y", "c", "l", "i", "w", "r"], curvas, ncols=3,
             etiquetas=("l", {r"$\sigma=1$": "fin", r"$\sigma=2$": "fin",
                              r"$\sigma=4$": "fin"}))



# ===========================================================================
# Tanda 8 — bloque EMPÍRICO de A5 (VAR/LP de Galí y Ramey) + labor share de A1
# ---------------------------------------------------------------------------
# Reproduce en B&N las figuras a color del mazo A5 (bloque VAR de Galí y bloque
# LP de choques tecnológicos/gasto público) y la del labor share de EUA (A1),
# sobre datos cacheados. Mapeo PNG (color) → PDF (B&N):
#   datos_Gali.png              → fig_datos_gali.pdf            (A5 frame ~125)
#   irfPythonVAR.png            → fig_irf_var_gali.pdf          (A5 frame ~202)
#   irf_cumPythonVAR.png        → fig_irf_cum_var_gali.pdf      (A5 frame ~209)
#   fevdPythonVAR.png           → fig_fevd_var_gali.pdf         (A5 frame ~216)
#   comparacionIRFs.png         → fig_comparacion_irfs_gali.pdf (A5 frame ~297)
#   ProductivityIRF.png         → fig_productivity_lp_irf.pdf   (A5 frame ~851)
#   ProductivityDecomposition.png → fig_productivity_lp_fevd.pdf(A5 frame ~862)
#   GovernmentIRF.png           → fig_government_lp_irf.pdf     (A5 frame ~973)
#   GovernmentDecomposition.png → fig_government_lp_fevd.pdf    (A5 frame ~986)
#   laborShare_usa.png          → fig_labor_share_usa.pdf       (A1 frame ~539)
# SALVAGUARDA: el frame de GovernmentDecomposition AFIRMA "<12% de la varianza
# del PIB"; fig_government_lp_fevd verifica esa cota en tiempo de ejecución y
# aborta (deja el PNG original) si su reproducción la contradijera.
# ===========================================================================
def _gali_var_diff(refresh: bool = False) -> pd.DataFrame:
    """Sistema bivariado de Galí en primeras diferencias: [Δlog ingreso por
    hora, Δlog horas], ambos ×100 (%), sobre el snapshot gali1999.csv
    (OPHNFB, HOANBS). Muestra completa 1948–hoy (incluye COVID, como el PNG
    original a color)."""
    cache = _snapshot_puremacro("gali1999.csv", GALI_CSV_SRC, refresh=refresh)
    g = pd.read_csv(cache)
    g["date"] = pd.to_datetime(g["date"])
    g = g.set_index("date").sort_index()
    return pd.concat({
        "dprod": 100.0 * np.log(g["ophnfb"]).diff(),
        "dhrs": 100.0 * np.log(g["hoanbs"]).diff(),
    }, axis=1).dropna()


def datos_productividad_lp(*, refresh: bool = False) -> pd.DataFrame:
    """Choque tecnológico (Fernald dtfp_util) + PIB, productividad y horas en
    100·log de nivel, trimestral 1947–2019 (pre-COVID, como Ramey 2016).
    HOANBS se baja de FRED y se cachea en data_curso/ si falta."""
    fer = fernald_tfp(refresh=refresh).set_index("date")
    gdp = fred_series("GDPC1", refresh=refresh)
    oph = fred_series("OPHNFB", refresh=refresh)
    hrs = fred_series("HOANBS", refresh=refresh)
    df = pd.DataFrame({
        "tech": fer["dtfp_util"],
        "gdp": 100.0 * np.log(gdp),
        "lprod": 100.0 * np.log(oph),
        "hours": 100.0 * np.log(hrs),
    }).sort_index()
    return df.loc[:"2019-12-31"].dropna()


def _lp_fevd_share(df: pd.DataFrame, y: str, x: str, horizons,
                   n_lags: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """FEVD por proyección local (Gorodnichenko–Lee 2020): participación del
    error de pronóstico de ``y`` a horizonte h explicada por el choque
    observado ``x`` (tratado como blanco y serialmente incorrelado).

    Con ``y`` en 100·log de nivel, el coeficiente β_h de la LP
    (y_{t+h}−y_{t−1} sobre x_t y rezagos) ES la IRF de nivel; la parte del
    error de pronóstico a h pasos debida al choque tiene varianza
    (Σ_{j≤h} β_j²)·σ_x². El denominador MSE_y(h) es la varianza del residuo
    de proyectar y_{t+h}−y_{t−1} sobre la constante y los rezagos SIN el
    choque contemporáneo (la forma reducida, cuyo error es el error de
    pronóstico h pasos). Requiere ``horizons`` = rango contiguo desde 0.
    Devuelve (betas, shares) alineados con ``horizons`` (shares en [0,1])."""
    hs = list(horizons)
    sub0 = df[[y, x]].dropna()
    sx2 = float(np.var(sub0[x].to_numpy(), ddof=1))
    betas: dict[int, float] = {}
    mse: dict[int, float] = {}
    for h in hs:
        d = df[[y, x]].copy()
        d["_dy"] = d[y].shift(-h) - d[y].shift(1)
        cols = [d["_dy"], pd.Series(1.0, index=d.index, name="_c"), d[x]]
        for l in range(1, n_lags + 1):
            cols.append(d[x].shift(l).rename(f"_x{l}"))
            cols.append(d[y].shift(l).rename(f"_y{l}"))
        M = pd.concat(cols, axis=1).dropna()
        yv = M["_dy"].to_numpy()
        Xf = M.drop(columns=["_dy"]).to_numpy()
        betas[h] = float(np.linalg.lstsq(Xf, yv, rcond=None)[0][1])  # x_t = col 1
        Xr = np.delete(Xf, 1, axis=1)  # forma reducida: sin el choque contemp.
        br = np.linalg.lstsq(Xr, yv, rcond=None)[0]
        mse[h] = float(np.var(yv - Xr @ br, ddof=1))
    shares = np.array([
        (min(sum(betas[j] ** 2 for j in hs if j <= h) * sx2 / mse[h], 1.0)
         if mse[h] > 0 else np.nan) for h in hs])
    return np.array([betas[h] for h in hs]), shares


def _norm_signo(irf: np.ndarray, resp_idx: int, sh_idx: int) -> float:
    """Signo (+1/−1) que hace positiva la respuesta en impacto de la
    variable ``resp_idx`` ante el choque ``sh_idx`` (normalización de la
    identificación estructural)."""
    return 1.0 if irf[0, resp_idx, sh_idx] >= 0 else -1.0


# ranura: ancha  usos: Slides05 (frame sin título, l. 80)
def fig_datos_gali(refresh: bool = False) -> None:
    """datos_Gali.png → fig_datos_gali.pdf. Las tres series que motivan el
    VAR: ingreso por hora x_t, horas totales H_t y horas por persona h_t,
    todas con tendencia (I(1)) — la premisa del frame siguiente.

    NOTACIÓN: el mazo A5 (Slides05mav.tex:133) reserva y_t para el VECTOR
    del VAR y llama x_t al ingreso por hora; las etiquetas de esta figura
    siguen esa convención. Tres paneles en fila a ranura «ancha»; el frame
    no tiene título, así que los títulos de panel nombran cada serie."""
    import matplotlib.dates as mdates
    import matplotlib.ticker as mticker
    cache = _snapshot_puremacro("gali1999.csv", GALI_CSV_SRC, refresh=refresh)
    g = pd.read_csv(cache)
    g["date"] = pd.to_datetime(g["date"])
    g = g.set_index("date").sort_index()
    ing = np.log(g["ophnfb"])
    htot = np.log(g["hoanbs"])
    hpc = np.log(g["hoanbs"] / g["cnp16ov"])

    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"],
                             layout="constrained")
    # El título nombra la serie; el símbolo del mazo y la unidad van en el
    # eje y (un título con símbolo no cabe en un tercio de la ranura).
    series = [
        (axes[0], ing, "Ingreso por hora", "$x_t$ (log)"),
        (axes[1], htot, "Horas totales", "$H_t$ (log)"),
        (axes[2], hpc, "Horas por persona", "$h_t$ (log)"),
    ]
    anos = pd.to_datetime(["1960-01-01", "1990-01-01", "2020-01-01"])
    for ax, s, tit, ylab in series:
        ax.plot(s.index, s.values, **{**S1, "linewidth": 1.5})
        ax.set_title(tit)
        ax.set_ylabel(ylab)
        ax.set_xlim(s.index[0], s.index[-1])
        ax.set_xticks(anos)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        # Pasos de 0,1/0,2/0,5: marcas de un decimal, que dejan al tercio de
        # ranura el ancho que el título «Horas por persona» necesita.
        ax.yaxis.set_major_locator(
            mticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    guardar(fig, "fig_datos_gali.pdf")



def _panel_irf_2x2(fig, axes, irf, lo, hi, titulo=None, mensaje=None, *,
                   ylabel: str = "Respuesta (%)", nota_xy=(0.60, 0.82),
                   nota_borde: str = "hi", nota_k: int = 2) -> None:
    """Rellena una parrilla 2×2 (filas: ingreso por hora, horas; columnas:
    oferta, demanda) con la IRF y su banda 90 %; usado por la IRF por periodo
    y la acumulada. Sin suptítulo ni leyenda: el título del frame lleva el
    mensaje y la banda se nombra una vez, en NOTA, dentro del panel
    demanda → ingreso: el texto en la fracción de ejes ``nota_xy`` y una
    flecha al borde ``nota_borde`` («hi»/«lo») de la banda en h=``nota_k``.
    ``titulo`` y ``mensaje`` se conservan por compatibilidad y se ignoran."""
    hs = np.arange(irf.shape[0])
    celdas = [
        (axes[0, 0], 0, 0, "Oferta → ingreso por hora"),
        (axes[0, 1], 0, 1, "Demanda → ingreso por hora"),
        (axes[1, 0], 1, 0, "Oferta → horas"),
        (axes[1, 1], 1, 1, "Demanda → horas"),
    ]
    for ax, i, j, sub in celdas:
        ax.fill_between(hs, lo[:, i, j], hi[:, i, j], color=BANDA,
                        linewidth=0, zorder=1)
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
        ax.plot(hs, irf[:, i, j], marker="o", ms=2.4, zorder=3,
                **{**S1, "linewidth": 1.4})
        ax.set_title(sub)
        ax.set_xticks(hs[::5])
    axes[1, 0].set_xlabel("Trimestres tras el choque")
    axes[1, 1].set_xlabel("Trimestres tras el choque")
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel(ylabel)
    # La banda, nombrada una vez, en demanda → ingreso: el llamador dice qué
    # rincón queda libre (abajo en la IRF por periodo, arriba en la acumulada).
    ax = axes[0, 1]
    borde = hi if nota_borde == "hi" else lo
    ax.annotate("banda 90 %", xy=(nota_k, borde[nota_k, 0, 1]),
                xycoords="data", xytext=nota_xy, textcoords="axes fraction",
                color=NOTA, ha="left", va="center", arrowprops=FLECHA)



# ranura: ancha  usos: Slides05 «Funciones de impulso respuesta» (l. 163)
def fig_irf_var_gali(refresh: bool = False) -> None:
    """irfPythonVAR.png → fig_irf_var_gali.pdf. IRF por periodo del VAR(3)
    en diferencias con identificación recursiva (Cholesky, ingreso primero):
    la demanda no mueve el ingreso en impacto por construcción. Parrilla 2×2
    a ranura «ancha»; banda 90 % bootstrap anotada en el panel."""
    from puremacro.var.identify.cholesky import cholesky_svar
    Ya = _gali_var_diff(refresh=refresh)[["dprod", "dhrs"]].to_numpy()
    res = cholesky_svar(Ya, p=3, horizon=15, n_boot=500, seed=0)
    fig, axes = plt.subplots(2, 2, figsize=LAMINA["ancha"], sharex=True,
                             layout="constrained")
    _panel_irf_2x2(fig, axes, res.irf_point, res.irf_lower, res.irf_upper,
                   ylabel="Respuesta (%)", nota_xy=(0.60, 0.20),
                   nota_borde="lo")
    guardar(fig, "fig_irf_var_gali.pdf")



# ranura: ancha  usos: Slides05 «Apéndice: funciones de impulso respuesta acumuladas» (l. 1075)
def fig_irf_cum_var_gali(refresh: bool = False) -> None:
    """irf_cumPythonVAR.png → fig_irf_cum_var_gali.pdf. IRF ACUMULADA (nivel):
    con las series en diferencias, la suma acumulada de la IRF es la
    respuesta del nivel. La oferta mueve el ingreso de forma permanente.
    Parrilla 2×2 a ranura «ancha»; la banda (cumsum de los percentiles
    bootstrap, aproximación) se anota en el panel."""
    from puremacro.var.identify.cholesky import cholesky_svar
    Ya = _gali_var_diff(refresh=refresh)[["dprod", "dhrs"]].to_numpy()
    res = cholesky_svar(Ya, p=3, horizon=15, n_boot=500, seed=0)
    # Banda acumulada: cumsum de los percentiles (aproximación declarada; el
    # objeto de resultado no expone las réplicas bootstrap individuales).
    cum = np.cumsum(res.irf_point, axis=0)
    lo = np.cumsum(res.irf_lower, axis=0)
    hi = np.cumsum(res.irf_upper, axis=0)
    fig, axes = plt.subplots(2, 2, figsize=LAMINA["ancha"], sharex=True,
                             layout="constrained")
    _panel_irf_2x2(fig, axes, cum, lo, hi, ylabel="Acumulada (%)")
    guardar(fig, "fig_irf_cum_var_gali.pdf")



# ranura: ancha  usos: Slides05 «Descomposición de la varianza» (l. 170)
def fig_fevd_var_gali(refresh: bool = False) -> None:
    """fevdPythonVAR.png → fig_fevd_var_gali.pdf. FEVD apilada (oferta +
    demanda) del ingreso y de las horas: la oferta explica casi toda la
    varianza del ingreso y casi nada la de las horas. Dos paneles a ranura
    «ancha»; los choques se nombran junto a la última barra, con su cuota."""
    from puremacro.var import fevd as var_fevd, fit_var
    from puremacro.var.identify.cholesky import cholesky_factor
    Ya = _gali_var_diff(refresh=refresh)[["dprod", "dhrs"]].to_numpy()
    A_list, _c, Sigma, _r, _X = fit_var(Ya, 3)
    B0 = cholesky_factor(Sigma)
    fev = var_fevd(A_list, B0, 15)  # (H+1, var, choque)
    hs_sel = [0, 2, 4, 8, 14]
    x = np.arange(len(hs_sel))
    ancho = 0.62
    s_of = np.array([[fev[h, v, 0] for h in hs_sel] for v in (0, 1)])  # oferta
    s_de = 1.0 - s_of
    of_ing = 100 * fev[14, 0, 0]
    of_hrs = 100 * fev[14, 1, 0]
    if not (of_ing > 80.0 and of_hrs < 20.0):
        raise RuntimeError(
            "se esperaba que la oferta dominara el ingreso y casi no las "
            f"horas; salió {of_ing:.0f}% y {of_hrs:.0f}%")

    fig, axes = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharey=True,
                             layout="constrained")
    for ax, v, tit in ((axes[0], 0, "Ingreso por hora"),
                       (axes[1], 1, "Horas de trabajo")):
        ax.bar(x, 100 * s_of[v], ancho, color=BARRA_GRIS[0],
               hatch=BARRA_HATCH[0], edgecolor=FONDO, linewidth=0.8)
        ax.bar(x, 100 * s_de[v], ancho, bottom=100 * s_of[v],
               color=BARRA_GRIS[1], hatch=BARRA_HATCH[1], edgecolor=FONDO,
               linewidth=0.8)
        ax.set_xticks(x, [str(h) for h in hs_sel])
        ax.set_xlabel("Horizonte h (trimestres)")
        ax.set_ylim(0, 100)
        ax.set_title(tit)
        ax.grid(axis="x", visible=False)
        # Nombre y cuota de cada choque junto a la última barra (h=14).
        of = 100 * s_of[v][-1]
        de = 100 - of
        xr = x[-1] + ancho / 2 + 0.08
        ax.text(xr, of / 2, f"oferta  {of:.0f} %", ha="left", va="center",
                color=TEXTO)
        ax.text(xr, of + de / 2, f"demanda  {de:.0f} %", ha="left",
                va="center", color=TEXTO)
        ax.set_xlim(-0.55, x[-1] + 1.65)
    axes[0].set_ylabel("% de la varianza")
    guardar(fig, "fig_fevd_var_gali.pdf")



# ranura: ancha  usos: Slides05 (frame sin título, l. 288; el mapeo sugería
# dos_tercios, pero una parrilla 2×2 con dos series por panel no cabe ahí:
# incluir a width=\linewidth, el frame no tiene título y sobra alto)
def fig_comparacion_irfs_gali(refresh: bool = False) -> None:
    """comparacionIRFs.png → fig_comparacion_irfs_gali.pdf. Misma IRF por
    periodo bajo dos identificaciones: recursiva (Cholesky) vs largo plazo
    (Blanchard–Quah). La identificación importa, sobre todo en impacto.
    Parrilla 2×2 a ranura «ancha» (la misma parrilla que fig_irf_var_gali);
    las dos identificaciones se nombran con etiquetas directas en el punto
    de impacto del panel oferta → ingreso por hora."""
    from puremacro.var import irf as var_irf, fit_var
    from puremacro.var.identify.cholesky import cholesky_factor
    Ya = _gali_var_diff(refresh=refresh)[["dprod", "dhrs"]].to_numpy()
    H = 15
    A_list, _c, Sigma, _r, _X = fit_var(Ya, 3)
    irf_rec = var_irf(A_list, cholesky_factor(Sigma), H)          # recursiva
    resb = bq_svar(Ya, p=3, horizon=H, permanent_var_idx=0, n_boot=1, seed=0)
    irf_lr = np.diff(resb.irf_point, axis=0,
                     prepend=np.zeros((1, 2, 2)))                 # largo plazo
    # Normaliza el signo de cada choque en ambas identificaciones: oferta
    # (col 0) sube el ingreso en impacto; demanda (col 1) sube las horas.
    for irf in (irf_rec, irf_lr):
        irf[:, :, 0] *= _norm_signo(irf, 0, 0)
        irf[:, :, 1] *= _norm_signo(irf, 1, 1)

    hs = np.arange(H + 1)
    fig, axes = plt.subplots(2, 2, figsize=LAMINA["ancha"], sharex=True,
                             layout="constrained")
    celdas = [
        (axes[0, 0], 0, 0, "Oferta → ingreso por hora"),
        (axes[0, 1], 0, 1, "Demanda → ingreso por hora"),
        (axes[1, 0], 1, 0, "Oferta → horas"),
        (axes[1, 1], 1, 1, "Demanda → horas"),
    ]
    for ax, i, j, sub in celdas:
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
        ax.plot(hs, irf_rec[:, i, j], marker="o", ms=2.2, zorder=3,
                label="recursiva", **{**S1, "linewidth": 1.4})
        ax.plot(hs, irf_lr[:, i, j], marker="s", ms=2.2, zorder=3,
                label="largo plazo", **{**S2, "linewidth": 1.4})
        ax.set_title(sub)
        ax.set_xticks(hs[::5])
        ax.set_ymargin(0.10)   # que el impacto de BQ no toque el borde
    axes[1, 0].set_xlabel("Trimestres tras el choque")
    axes[1, 1].set_xlabel("Trimestres tras el choque")
    axes[0, 0].set_ylabel("Respuesta (%)")
    axes[1, 0].set_ylabel("Respuesta (%)")
    # Etiquetas directas en el impacto del primer panel: ahí las dos
    # respuestas nacen separadas (0.83 vs 0.70) y a su derecha no hay línea.
    ax = axes[0, 0]
    ax.annotate("recursiva (Cholesky)", xy=(0, irf_rec[0, 0, 0]),
                xytext=(5, 0), textcoords="offset points", ha="left",
                va="center", color=S1["color"])
    ax.annotate("largo plazo (BQ)", xy=(0, irf_lr[0, 0, 0]),
                xytext=(5, -4), textcoords="offset points", ha="left",
                va="center", color=S2["color"])
    guardar(fig, "fig_comparacion_irfs_gali.pdf")



# ranura: ancha  usos: Slides05 «Apéndice: la respuesta al choque tecnológico, por proyección local» (l. 1085)
def fig_productivity_lp_irf(refresh: bool = False) -> None:
    """ProductivityIRF.png → fig_productivity_lp_irf.pdf. IRF por proyección
    local (Jordà, lp_hac con EE Newey–West) del PIB, la productividad y las
    horas ante un choque tecnológico de 1 d.e. (Fernald dtfp_util). Tres
    paneles en fila a ranura «ancha»; banda 90 % anotada en el primero."""
    from puremacro.lp.jorda import lp_hac
    df = datos_productividad_lp(refresh=refresh)
    sig = float(np.std(df["tech"].to_numpy(), ddof=1))
    H = 20
    hs = np.arange(H + 1)
    paneles = [("gdp", "PIB real"), ("lprod", "Productividad laboral"),
               ("hours", "Horas")]
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharex=True,
                             layout="constrained")
    for k, (ax, (col, tit)) in enumerate(zip(axes, paneles)):
        r = lp_hac(df, col, "tech", horizons=range(0, H + 1), n_lags=4)
        beta = sig * r["beta"].to_numpy()
        lo = sig * r["lo"].to_numpy()
        hi = sig * r["hi"].to_numpy()
        ax.fill_between(hs, lo, hi, color=BANDA, linewidth=0, zorder=1)
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
        ax.plot(hs, beta, marker="o", ms=2.2, zorder=3,
                **{**S1, "linewidth": 1.4})
        ax.set_title(tit)
        ax.set_xticks(hs[::4])
        if k == 0:
            ax.annotate("banda 90 %", xy=(4, hi[4]), xycoords="data",
                        xytext=(0.06, 0.93), textcoords="axes fraction",
                        color=NOTA, ha="left", va="top", arrowprops=FLECHA)
    axes[1].set_xlabel("Trimestres tras el choque")   # eje compartido
    axes[0].set_ylabel("Respuesta (%) a 1 d.e.")
    guardar(fig, "fig_productivity_lp_irf.pdf")



# ranura: dos_tercios  usos: Slides05 «Apéndice: ¿qué fracción de la varianza del PIB explica el choque tecnológico?» (l. 1094)
def fig_productivity_lp_fevd(refresh: bool = False) -> None:
    """ProductivityDecomposition.png → fig_productivity_lp_fevd.pdf. FEVD por
    proyección local (Gorodnichenko–Lee 2020): fracción del error de
    pronóstico del PIB y de las horas atribuible al choque tecnológico. Dos
    paneles a ranura «dos_tercios»; la cuota se escribe sobre cada segmento."""
    df = datos_productividad_lp(refresh=refresh)
    hs_sel = [0, 4, 8, 12, 16, 20]
    _b_y, sh_y = _lp_fevd_share(df, "gdp", "tech", range(0, 21))
    _b_h, sh_h = _lp_fevd_share(df, "hours", "tech", range(0, 21))
    x = np.arange(len(hs_sel))
    ancho = 0.62
    fig, axes = plt.subplots(1, 2, figsize=LAMINA["dos_tercios"], sharey=True,
                             layout="constrained")
    for ax, sh, tit in ((axes[0], sh_y, "PIB real"),
                        (axes[1], sh_h, "Horas")):
        tec = 100 * np.array([sh[h] for h in hs_sel])
        _fevd_lp_barras(ax, x, tec, ancho, "choque\ntecnológico",
                        nombre_xy=(1.6, 34), flecha_k=3)
        ax.set_xticks(x, [str(h) for h in hs_sel])
        ax.set_xlabel("Horizonte h (trimestres)")
        ax.set_title(tit)
    axes[0].set_ylabel("% de la varianza")
    guardar(fig, "fig_productivity_lp_fevd.pdf")



# ranura: ancha  usos: Slides05 (frame sin título, l. 824)
def fig_government_lp_irf(refresh: bool = False) -> None:
    """GovernmentIRF.png → fig_government_lp_irf.pdf. IRF por proyección local
    del gasto público y del PIB ante un choque de noticias militares (Ramey),
    el instrumento narrativo del gasto: el gasto sube y arrastra al PIB. Dos
    paneles a ranura «ancha»; banda 90 % Newey–West anotada en el segundo."""
    from puremacro.lp.jorda import lp_hac
    d = datos_rz(refresh=refresh).loc["1947-01-01":"2015-12-31"]
    H = 20
    hs = np.arange(H + 1)
    fig, axes = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharex=True,
                             layout="constrained")
    for k, (ax, col, tit) in enumerate(((axes[0], "g", "Gasto público"),
                                        (axes[1], "y", "PIB real"))):
        r = lp_hac(d, col, "news", horizons=range(0, H + 1), n_lags=4)
        ax.fill_between(hs, r["lo"], r["hi"], color=BANDA, linewidth=0,
                        zorder=1)
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
        ax.plot(hs, r["beta"], marker="o", ms=2.2, zorder=3,
                **{**S1, "linewidth": 1.4})
        ax.set_title(tit)
        ax.set_xlabel("Trimestres tras el choque")
        ax.set_xticks(hs[::4])
        if k == 1:   # bajo cero, a la izquierda del panel del PIB, no hay nada
            lo = np.asarray(r["lo"], dtype=float)
            ax.annotate("banda 90 %", xy=(3, lo[3]), xycoords="data",
                        xytext=(0.05, 0.07), textcoords="axes fraction",
                        color=NOTA, ha="left", va="bottom", arrowprops=FLECHA)
    axes[0].set_ylabel("% del PIB potencial")
    guardar(fig, "fig_government_lp_irf.pdf")



# ranura: dos_tercios  usos: Slides05 «Apéndice: FEVD del gasto público» (l. 1386)
def fig_government_lp_fevd(refresh: bool = False) -> None:
    """GovernmentDecomposition.png → fig_government_lp_fevd.pdf. FEVD-LP del
    PIB atribuible al choque de gasto público. Un panel a ranura
    «dos_tercios»; la cota del 12 % se dibuja y se anota en NOTA.

    SALVAGUARDA: el frame AFIRMA que el gasto público explica MENOS DEL 12%
    de la varianza del PIB. Se verifica que el máximo sobre los horizontes
    quede < 12%; si la reproducción lo contradijera, se aborta (el mazo
    conserva el PNG original) en lugar de publicar una figura que niega el
    texto."""
    d = datos_rz(refresh=refresh).loc["1947-01-01":"2015-12-31"]
    hs_sel = [0, 4, 8, 12, 16, 20]
    _b, sh = _lp_fevd_share(d, "y", "news", range(0, 21))
    max_pct = float(100 * np.nanmax(sh))
    if max_pct >= 12.0:
        raise RuntimeError(
            f"la reproducción da hasta {max_pct:.1f}% de la varianza del PIB "
            "por el choque de gasto — contradice la afirmación '<12%' del "
            "frame; NO se publica (se conserva GovernmentDecomposition.png).")

    x = np.arange(len(hs_sel))
    ancho = 0.62
    gob = 100 * np.array([sh[h] for h in hs_sel])
    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    # Las cuotas van al costado de cada barra, a su altura: encima de la
    # barra, la discontinua del 12 % cruzaba las de h = 12, 16 y 20.
    _fevd_lp_barras(ax, x, gob, ancho, "choque de\ngasto público",
                    nombre_xy=(1.5, 34), flecha_k=3, etiqueta_lado=True)
    ax.axhline(12.0, color=TINTA, lw=0.9, ls=(0, (5, 2)), zorder=4)
    # Halo de tarjeta: el rótulo cae sobre el gris claro de «otros choques».
    cota = ax.annotate("cota del 12 %", xy=(x[0] - ancho / 2, 12.0),
                       xytext=(0, 3), textcoords="offset points", color=NOTA,
                       ha="left", va="bottom")
    cota.set_path_effects(_halo(FONDO))

    ax.set_xticks(x, [str(h) for h in hs_sel])
    ax.set_xlabel("Horizonte h (trimestres)")
    ax.set_ylabel("% de la varianza del PIB")
    guardar(fig, "fig_government_lp_fevd.pdf")



# ranura: dos_tercios  usos: Slides01mav.tex (marco 41, «El labor share de EUA fue casi constante --- hasta ~2000»; width=.78\linewidth)
def fig_labor_share_usa(refresh: bool = False) -> None:
    """laborShare_usa.png → fig_labor_share_usa.pdf. El labor share de EUA
    (índice BLS PRS85006173, base 2012=100) reexpresado como % anclando la
    base 2012 al ≈62% del sector empresarial no agrícola: plano de la
    posguerra a ≈2000 (hecho 3 de Kaldor) y en caída desde entonces.

    La lámina de A1 pide al alumno LOCALIZAR el quiebre, así que la figura
    tiene que dejarlo ver: el eje se ciñe al rango de la serie (≈59–72%) en
    vez del 0–100 que la aplastaba en una recta horizontal, y no se marca el
    año con una vertical —eso es lo que el alumno tiene que encontrar—.

    Dibujo a ranura «dos_tercios»: una serie con su valor final como etiqueta
    directa; la referencia de 2012 y la caída desde 2000 en NOTA. Sin título
    ni nota de fuente (van en la lámina)."""
    prs = fred_series("PRS85006173", refresh=refresh)
    ANCLA = 0.62  # labor share del sector empresarial no agrícola ≈ 62% en 2012
    anual = (ANCLA * prs).groupby(prs.index.year).mean()
    anual.index = pd.to_datetime([f"{y}-07-01" for y in anual.index])

    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    ax.axhline(100 * ANCLA, color=SPINE, lw=0.9, ls=(0, (5, 2.5)), zorder=2)
    ax.plot(anual.index, anual.values, **{**S1, "linewidth": 1.5})
    ax.annotate(f"{anual.iloc[-1]:.0f}%", xy=(anual.index[-1], float(anual.iloc[-1])),
                xytext=(4, -1), textcoords="offset points", color=TINTA,
                ha="left", va="center")
    ax.annotate(f"referencia {100 * ANCLA:.0f}% (base 2012)",
                xy=(anual.index[2], 100 * ANCLA), xytext=(0, 3),
                textcoords="offset points", color=NOTA, ha="left", va="bottom")

    # La caída se mide contra el año 2000 y se imprime (sin afirmarla de
    # memoria): va como lectura corta en NOTA, no como título. El último año
    # puede ir a medias (hoy 2026 trae un solo trimestre): se dice, no se
    # disfraza de promedio anual completo.
    en2000 = anual[anual.index.year == 2000]
    base = float(en2000.iloc[0]) if len(en2000) else float(anual.iloc[0])
    caida = base - float(anual.iloc[-1])
    ult_anio = int(prs.index[-1].year)
    n_ult = int((prs.index.year == ult_anio).sum())
    lectura = menos(f"caída desde 2000: -{caida:.0f} pp")
    if n_ult == 1:
        lectura += f"\n(último punto: {ult_anio}T1)"
    elif n_ult < 4:
        lectura += f"\n(último punto: {n_ult} trimestres de {ult_anio})"
    ax.annotate(lectura, xy=(0.97, 0.96), xycoords="axes fraction",
                color=NOTA, ha="right", va="top")
    ax.set_ylabel("Labor share (%)")
    # Un eje 0–100 sobre una serie que vive entre ≈59% y ≈72% la convierte en
    # una recta horizontal y esconde el quiebre. El eje se ciñe al rango de la
    # serie (con la referencia de 2012 siempre dentro).
    lo = min(float(anual.min()), 100 * ANCLA)
    hi = max(float(anual.max()), 100 * ANCLA)
    margen = max(1.5, 0.10 * (hi - lo))
    ax.set_ylim(lo - margen, hi + margen)
    ax.set_xlim(anual.index[0] - pd.Timedelta(days=730),
                anual.index[-1] + pd.Timedelta(days=365 * 7))
    decadas = pd.date_range("1950-01-01", "2030-01-01", freq="20YS")
    ax.set_xticks(decadas, [str(t.year) for t in decadas])
    guardar(fig, "fig_labor_share_usa.pdf")



def _fred_puremacro(series_id: str, *, refresh: bool = False) -> pd.Series:
    """Serie FRED descargada con el *fetcher de puremacro* y cacheada en
    ``data_curso/{ID}.csv`` con el mismo formato que ``fred_series``.

    REGLA del proyecto: los datos vienen SIEMPRE de puremacro. Firma verificada
    con inspect.signature → ``fetch_fred(series_id, *, timeout=30.0) -> pd.Series``
    (puremacro 0.92). Se usa solo para las series de capital/depreciación de la
    BEA que no venían ya cacheadas; no se toca nada bajo ``puremacro/fetch/``."""
    from puremacro.fetch import fetch_fred  # solo lectura
    DATA.mkdir(exist_ok=True)
    cache = DATA / f"{series_id}.csv"
    if not cache.exists() or refresh:
        s = fetch_fred(series_id).dropna()
        pd.DataFrame({"observation_date": s.index,
                      series_id: s.to_numpy()}).to_csv(cache, index=False)
        print(f"  [descargado puremacro] {cache.name}")
    return fred_series(series_id)  # relectura con el parser estándar del módulo


# ranura: dos_tercios  usos: Slides01mav.tex (marco 37, «Hall y Kehoe se replican entre sí, pero su K/Y se duplica: sólo la BEA es estable»; width=.62\linewidth)
def fig_ky_nipa3(refresh: bool = False) -> None:
    """KY_nipa3.png (ráster) → graphs/fig_ky_nipa3.pdf (vectorial, B&N).

    Capital/PIB de EUA por tres vías (frames 'El método de Hall' y 'El método
    de Kehoe' de Slides01mav.tex):

    * **Hall** — senda de crecimiento balanceado: ``1+g=(I_{t2}/I_{t1})^{1/(t2-t1)}``,
      ``K_0 = I_1/(g+δ)`` con δ *asumida* (la 'encontrada para EUA', que aquí es
      la que estima Kehoe), e inventario perpetuo ``K_t=(1-δ)K_{t-1}+I_t``.
    * **Kehoe** — estima ``(K_0, δ)`` a la vez con dos momentos de senda
      balanceada sobre una ventana tranquila [1960,2000]:
        ``mean(DEP_t/PIB_t) = δ·mean(K_{t-1}/PIB_t)``  y
        ``K_0/PIB_1 = mean(K_{t-1}/PIB_t)``.
    * **BEA** — serie publicada: acervo neto de activos fijos privados a coste
      corriente (K1PTOTL1ES000) sobre el PIB nominal (GDPA).

    Datos (todos vía puremacro): inversión real GPDIC1 y PIB real GDPC1 ya
    cacheados en data_curso/ (fetchers de puremacro); las series BEA que
    faltaban (GPDI, M1PTOTL1ES000, K1PTOTL1ES000, GDPA) se descargan con
    ``puremacro.fetch.fetch_fred`` y se cachean.

    Cómputo: el inventario perpetuo se hace con **numpy** (DECLARADO: puremacro
    no trae ese helper) y el sistema de Kehoe se resuelve con
    ``puremacro.numerics.minimize`` (firma verificada:
    ``minimize(fun, x0, args=(), method=None, ...)``; es el minimizador de SciPy
    reexpuesto por puremacro) minimizando la suma de cuadrados de los dos
    residuos con cotas L-BFGS-B.

    Notas de fidelidad (declaradas): (i) el inventario perpetuo produce capital
    a precios *constantes* encadenados (base 2017), por lo que se compara contra
    el acervo BEA a coste corriente; ambos son K/PIB legítimos y quedan en el
    mismo rango (~2), aunque en niveles no idénticos por el abaratamiento
    relativo del capital. (ii) DEP se lleva a precios constantes con el deflactor
    de la inversión ``P_I = GPDI/GPDIC1`` (como en el cuaderno del curso), lo que
    da una δ sensata; deflactar con el del PIB la distorsiona. (iii) Hall/Kehoe
    arrancan en 1947 (datos cacheados GPDIC1/GDPC1); la serie BEA arranca en
    1929. La K/Y sube al principio: con muestra corta y ``K_0=I_1/(g+δ)`` el
    acervo inicial queda subestimado (el propio frame advierte que Hall 'es
    preferible cuando se dispone de suficientes datos').

    Dibujo a ranura «dos_tercios»: tres series con etiqueta directa (Hall,
    Kehoe, BEA) y la δ estimada en NOTA. Sin título ni nota de fuente."""
    # --- datos: cacheados (puremacro) + descarga puremacro de lo que falte ----
    def _anual_prom(sid: str) -> pd.Series:
        """Trimestral SAAR (cacheado) → nivel anual real (años completos)."""
        s = fred_series(sid, refresh=refresh)
        cnt = s.resample("YE").count()
        a = s.resample("YE").mean()[cnt >= 4]
        a.index = a.index.year
        return a.dropna()

    def _anual(sid: str, *, pm: bool = False) -> pd.Series:
        """Serie ya anual → indexada por año entero."""
        s = (_fred_puremacro(sid, refresh=refresh) if pm
             else fred_series(sid, refresh=refresh))
        a = s.copy()
        a.index = a.index.year
        return a[~a.index.duplicated()].dropna()

    Y = _anual_prom("GDPC1")     # PIB real anual (cacheado)
    I = _anual_prom("GPDIC1")    # inversión privada bruta real anual (cacheada)
    Inom = _anual_prom("GPDI") if (DATA / "GPDI.csv").exists() else None
    if Inom is None:  # nominal, para el deflactor de la inversión (descarga pm)
        s = _fred_puremacro("GPDI", refresh=refresh)
        cnt = s.resample("YE").count()
        Inom = s.resample("YE").mean()[cnt >= 4]
        Inom.index = Inom.index.year
        Inom = Inom.dropna()
    yrs = Y.index.intersection(I.index).intersection(Inom.index)
    Y, I, Inom = Y.loc[yrs], I.loc[yrs], Inom.loc[yrs]
    Yv, Iv = Y.to_numpy(), I.to_numpy()
    anios = list(yrs)

    # --- inventario perpetuo: numpy (DECLARADO: puremacro no trae este helper) -
    def inventario_perpetuo(inv: np.ndarray, delta: float, k0: float) -> np.ndarray:
        K = np.empty(len(inv))
        K[0] = k0
        for t in range(1, len(inv)):
            K[t] = (1.0 - delta) * K[t - 1] + inv[t]
        return K

    # crecimiento geométrico de la inversión real (senda balanceada, frame Hall)
    g = (Iv[-1] / Iv[0]) ** (1.0 / (len(Iv) - 1)) - 1.0

    # --- Kehoe: DEP real (deflactor de inversión P_I=GPDI/GPDIC1) + minimize ---
    M1P = _anual("M1PTOTL1ES000", pm=True) / 1000.0   # CFC privado nominal, $B
    P_I = (Inom / I).reindex(yrs)                      # deflactor de la inversión
    DEP = (M1P.reindex(yrs) / P_I)                     # DEP a precios constantes
    DEPv = DEP.to_numpy()
    w1, w2 = anios.index(1960), anios.index(2000)      # ventana tranquila (BGP)

    def _residuos(x):
        k0, delta = x
        K = inventario_perpetuo(Iv, delta, k0)
        kylag = K[:-1] / Yv[1:]          # K_{t-1}/PIB_t (capital rezagado, frame)
        dy = (DEPv / Yv)[1:]             # DEP_t/PIB_t
        m1 = np.nanmean(dy[w1:w2]) - delta * np.nanmean(kylag[w1:w2])
        m2 = k0 / Yv[0] - np.nanmean(kylag[w1:w2])
        return m1 * m1 + m2 * m2

    from puremacro.numerics import minimize  # = minimizador de SciPy (puremacro)
    sol = minimize(_residuos, x0=[2.5 * Yv[0], 0.05], method="L-BFGS-B",
                   bounds=[(0.3 * Yv[0], 5.0 * Yv[0]), (0.02, 0.20)],
                   options=dict(ftol=1e-16, gtol=1e-14, maxiter=8000))
    k0_kehoe, delta = float(sol.x[0]), float(sol.x[1])
    ky_kehoe = inventario_perpetuo(Iv, delta, k0_kehoe) / Yv

    # --- Hall: misma δ 'encontrada para EUA' (la de Kehoe), K_0 de la BGP ------
    k0_hall = Iv[0] / (g + delta)
    ky_hall = inventario_perpetuo(Iv, delta, k0_hall) / Yv

    # --- BEA: acervo neto de activos fijos privados (coste corriente) / PIB ----
    GDPA = _anual("GDPA", pm=True)                       # PIB nominal, $B
    K1P = _anual("K1PTOTL1ES000", pm=True) / 1000.0      # acervo neto priv., $B
    ky_bea = (K1P / GDPA).dropna().sort_index()

    # --- figura B&N -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=LAMINA["dos_tercios"], layout="constrained")
    ax.plot(anios, ky_hall, **{**S1, "linewidth": 1.5}, label="Hall")
    # Kehoe se rotula A MANO sobre su propio tramo separable (los primeros
    # años, antes de que converja con Hall): con etiquetar(donde="auto") el
    # rótulo caía al final de la serie BEA y el lector se la atribuía.
    ln_kehoe, = ax.plot(anios, ky_kehoe, **{**S3, "linewidth": 1.5},
                        label="_Kehoe")
    ax.plot(list(ky_bea.index), ky_bea.values, **{**S2, "linewidth": 1.5},
            label="BEA")

    ax.annotate(f"δ = {delta*100:.1f}%/año (estimada por Kehoe;\nHall la toma como dada)",
                xy=(0.02, 0.03), xycoords="axes fraction", color=NOTA,
                ha="left", va="bottom")

    fin = anios[-1]
    ax.set_ylabel("Capital / PIB")
    ax.set_xlim(1929, fin + 1)
    ax.set_ylim(0, max(float(np.nanmax(ky_bea.values)),
                       float(np.nanmax(ky_kehoe))) * 1.12)
    etiquetar(ax, donde="auto")
    _nombrar_linea(ax, ln_kehoe, 1957, arriba=True, nombre="Kehoe")

    guardar(fig, "fig_ky_nipa3.pdf")



# ranura: ancha  usos: Slides04mav.tex (marco 46, «Prudencia y ahorro precautorio: la desigualdad de Jensen sobre u'(c)»; width=.90\textwidth); también Slides03 (marco 22, columna 0.48) y Slides06 (marco 8, columna 0.46)
def fig_prudencia(refresh: bool = False) -> None:
    """42. Prudencia (u'''>0) y ahorro precautorio: Jensen sobre u'(c) (A4).

    ESQUEMA ANALÍTICO (sin datos): dos estados de consumo EQUIPROBABLES,
    c_L y c_H, con media c̄ = (c_L + c_H)/2.

    Panel izquierdo — CRRA, u(c) = c^{1-σ}/(1-σ) con σ = 2, de modo que
    u'(c) = c^{-σ} es CONVEXA (u''' = σ(σ+1)c^{-σ-2} > 0). Por Jensen el
    punto medio de la cuerda entre (c_L, u'(c_L)) y (c_H, u'(c_H)) queda
    POR ENCIMA de la curva: E[u'(c)] > u'(E[c]). En la ecuación de Euler
    u'(c_t) = β(1+r) E_t[u'(c_{t+1})], una E[u'] más alta pide más ahorro
    hoy si se mantienen los precios y las demás condiciones del problema.
    La brecha está en unidades de utilidad marginal, no en unidades de ahorro.

    Panel derecho — cuadrática, u(c) = a c − (b/2)c² con a = 1.8, b = 0.8,
    de modo que u'(c) = a − b c es LINEAL (u''' = 0). El hogar sigue siendo
    averso al riesgo (u'' = −b < 0) pero la cuerda coincide con la recta:
    la desigualdad de Jensen se vuelve IGUALDAD. En el problema interior
    estándar no aparece el canal de prudencia; restricciones vinculantes
    pueden crear otros motivos de ahorro. Ese contraste es el mensaje del frame de A4: la aversión
    al riesgo no basta; hace falta PRUDENCIA.

    Sustituye a graphs/precautionarySavings.png (único ráster a color que
    quedaba fuera del estándar B&N del curso). ``refresh`` se ignora: la
    figura es analítica y no toca la red.

    Dibujo a ranura «ancha» (dos paneles, A/B con título corto), anotaciones
    en NOTA. Sin título general ni nota de fuente.
    """
    del refresh  # figura analítica: sin datos ni descargas

    sigma = 2.0                      # CRRA del mazo A4
    a_q, b_q = 1.8, 0.8              # cuadrática con u'(c̄) = 1 en c̄ = 1
    cL, cH = 0.7, 1.3
    cbar = 0.5 * (cL + cH)

    up_crra = lambda c: c ** (-sigma)
    up_quad = lambda c: a_q - b_q * c

    cc = np.linspace(0.52, 1.58, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharey=True,
                                   layout="constrained")

    def panel(ax, up, estilo: dict) -> tuple[float, float]:
        """Dibuja u'(c), la cuerda y los tres consumos; regresa (u'(c̄), E[u'])."""
        ax.plot(cc, up(cc), **{**estilo, "linewidth": 1.6}, zorder=4)
        uL, uH = float(up(cL)), float(up(cH))
        ubar, eu = float(up(cbar)), 0.5 * (uL + uH)
        # Cuerda entre los dos estados: su punto medio ES E[u'(c)] porque
        # los estados son equiprobables.
        ax.plot([cL, cH], [uL, uH], color=TINTA, lw=0.9, ls=":", zorder=5)
        ax.plot([cL, cH], [uL, uH], "o", ms=4, color=TINTA, ls="none", zorder=6)
        # Guías verticales desde el eje hasta cada punto de la curva.
        for x, yv in ((cL, uL), (cbar, ubar), (cH, uH)):
            ax.plot([x, x], [0.0, yv], color=SPINE, lw=0.7, ls=":", zorder=2)
        ax.plot([cbar], [ubar], "o", ms=5.5, mfc=FONDO, mec=TINTA, mew=1.3,
                ls="none", zorder=7)
        ax.plot([cbar], [eu], "s", ms=5, color=TINTA, ls="none", zorder=7)
        ax.set_xlim(0.52, 1.58)
        ax.set_ylim(0.0, 2.35)
        ax.set_xticks([cL, cbar, cH])
        ax.set_xticklabels([r"$c_L$", r"$\bar{c}=E[c]$", r"$c_H$"])
        ax.set_xlabel("Consumo  $c$")
        return ubar, eu

    # --- panel izquierdo: CRRA (u''' > 0) -----------------------------------
    ubar1, eu1 = panel(ax1, up_crra, S1)
    # Guías horizontales para leer la brecha sobre el eje vertical.
    for yv in (ubar1, eu1):
        ax1.plot([0.52, cbar], [yv, yv], color=SPINE, lw=0.7, ls=":", zorder=2)
    ax1.annotate("", xy=(cbar, eu1), xytext=(cbar, ubar1),
                 arrowprops=dict(arrowstyle="<->", color=TINTA, lw=1.0),
                 zorder=8)
    ax1.annotate("brecha de Jensen\n"
                 r"$E[u'(c)]-u'(\bar{c})$" + f" = {eu1 - ubar1:.2f}",
                 xy=(cbar, 0.5 * (ubar1 + eu1)), xytext=(14, 22),
                 textcoords="offset points", color=NOTA,
                 va="center", ha="left", arrowprops=FLECHA, zorder=8)
    # Las dos alturas se leen sobre el eje izquierdo (zona vacía de la
    # curva): ahí no chocan ni con la cuerda ni con u'(c).
    # Con halo: la guía vertical de c_L (x = 0.7) llega hasta aquí y, sin
    # él, cruzaba los dos rótulos.
    for texto, yv, dy, va in ((r"$E[u'(c)]$", eu1, 2, "bottom"),
                              (r"$u'(E[c])$", ubar1, -3, "top")):
        t = ax1.annotate(texto, xy=(0.54, yv), xytext=(0, dy),
                         textcoords="offset points", color=NOTA,
                         ha="left", va=va, zorder=8)
        t.set_path_effects(_halo(FONDO))
    ax1.annotate(r"$u'(c)=c^{-\sigma}$", xy=(cc[-1], up_crra(cc[-1])),
                 xytext=(0, -8), textcoords="offset points", color=TINTA,
                 ha="right", va="top")
    ax1.set_title("A. CRRA ($\\sigma=2$): $u'''>0$")
    ax1.set_ylabel("Utilidad marginal  $u'(c)$")

    # --- panel derecho: cuadrática (u''' = 0) -------------------------------
    ubar2, eu2 = panel(ax2, up_quad, S2)
    ax2.annotate("cuerda y recta coinciden:\n"
                 r"$E[u'(c)]=u'(\bar{c})$" + ", brecha = 0",
                 xy=(cbar, ubar2), xytext=(6, 30),
                 textcoords="offset points", color=NOTA,
                 ha="left", va="bottom", arrowprops=FLECHA, zorder=8)
    ax2.annotate(r"$u'(c)=a-bc$", xy=(cc[0], up_quad(cc[0])),
                 xytext=(4, 6), textcoords="offset points", color=TINTA,
                 ha="left", va="bottom")
    # Arriba a la izquierda: las guías punteadas mueren en la recta
    # (u' <= 1.38 en este panel), así que por encima de 1.45 no hay nada
    # que cruce el texto; abajo lo atravesaban las de c_L y c̄.
    ax2.annotate("aversa al riesgo ($u''<0$),\nbrecha de Jensen nula",
                 xy=(0.03, 0.97), xycoords="axes fraction", color=NOTA,
                 va="top")

    ax2.set_title("B. Cuadrática: $u'''=0$")
    guardar(fig, "fig_prudencia.pdf")



# ranura: media  usos: Slides01mav.tex (marco 15, «2025--26: la IA encarece el capital --- ¿se rompe el hecho estilizado?»; columna 0.44, width=.92\linewidth)
def fig_dram_2026(refresh: bool = False) -> None:
    """42b. Precios de contrato de DRAM 2026: la IA encarece el capital (A1).

    ESQUEMA CON CIFRAS REPORTADAS (sin descarga): cambios trimestrales de
    precios de contrato de DRAM, como rangos publicados por TrendForce vía
    prensa especializada (feb--jun 2026):

      - PC DRAM, 2026T1:            +105 a +110 %
      - DRAM convencional, 2026T1:  +90  a +95  %
      - DRAM convencional, 2026T2:  +58  a +63  %  (proyección PREVIA al
        cierre del trimestre: la fuente es de feb--jun 2026 y el trimestre
        cerró el 30-jun-2026)

    TODO(profesor): sustituir la tercera fila por el dato REALIZADO de
    2026T2 en cuanto TrendForce lo publique (barra sólida, ``proy=False``,
    etiqueta sin «proy.») y, si se quiere conservar el mensaje de escasez,
    añadir 2026T3 como nueva proyección. Mientras tanto la barra queda
    rotulada como proyección previa al cierre, para no presentar como
    pronóstico un trimestre ya terminado.

    La barra de proyección va en blanco con borde discontinuo (el estado
    distinto se codifica en la forma, no solo en el gris). La línea punteada
    marca la caída secular promedio del precio relativo del equipo (PERIC,
    −4.8 % anual ≈ −1.2 % trimestral, 1947--2024): a la escala de este
    trimestre es visualmente indistinguible de cero, y ese contraste es el
    mensaje de la lámina. No hay serie oficial del spot de DRAM en FRED; la
    medición llega vía deflactores hedónicos con rezago --- ese hueco es
    parte de la lección de medición de A1.

    ``refresh`` se ignora: cifras citadas de prensa, no series descargadas.

    Dibujo a ranura «media»: el rango publicado se escribe dentro de cada
    barra; la fuente (TrendForce vía prensa) va en la lámina, no en la figura.
    """
    del refresh  # cifras citadas: sin datos ni descargas

    filas = [
        ("PC DRAM\n2026T1", 105.0, 110.0, False),
        ("DRAM conv.\n2026T1", 90.0, 95.0, False),
        # Proyección publicada ANTES del cierre de 2026T2 (30-jun-2026): se
        # rotula así para no presentarla como pronóstico de un trimestre que
        # ya cerró. Ver TODO(profesor) del docstring.
        ("DRAM conv.\n2026T2\n(proy. previa\nal cierre)",
         58.0, 63.0, True),
    ]
    secular = -1.2  # PERIC: −4.8% anual ≈ −1.2% trimestral, 1947–2024

    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    ypos = np.arange(len(filas))[::-1].astype(float)
    for y, (_, lo, hi, proy) in zip(ypos, filas):
        mid = 0.5 * (lo + hi)
        if proy:
            ax.barh(y, mid, height=0.62, color=FONDO, edgecolor=TINTA,
                    lw=1.0, linestyle=(0, (4, 2)), zorder=3)
        else:
            ax.barh(y, mid, height=0.62, color=BARRA_COLORES[2],
                    edgecolor=TINTA, lw=0.7, zorder=3)
        # Rango publicado como bigote sobre la barra (punto medio = barra).
        ax.plot([lo, hi], [y, y], color=TINTA, lw=1.2, ls="-", zorder=4)
        for x in (lo, hi):
            ax.plot([x, x], [y - 0.11, y + 0.11], color=TINTA, lw=1.2,
                    ls="-", zorder=4)
        # El rango, escrito dentro de la barra (tinta sobre gris claro).
        ax.annotate(f"+{lo:.0f}–{hi:.0f}%", xy=(3.0, y), xytext=(0, 0),
                    textcoords="offset points", color=TINTA, va="center",
                    ha="left", zorder=5)
    ax.axvline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
    ax.axvline(secular, color=NOTA, lw=1.0, ls=(0, (1.5, 2)), zorder=2)
    ax.set_ylim(-0.55, 3.15)
    ax.annotate("caída secular del equipo:\n" + menos("-1.2% t/t, invisible aquí"),
                xy=(secular, 2.64), xytext=(12, 4),
                textcoords="offset points", color=NOTA,
                va="center", ha="left", arrowprops=FLECHA, zorder=6)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f[0] for f in filas])
    ax.set_xlim(-10, 120)
    ax.set_xlabel("Cambio en el trimestre (%)")
    guardar(fig, "fig_dram_2026.pdf")



# ranura: ancha  usos: Slides02mav.tex (marco 22, «Sin el término de equipo, la prima por calificación debería haberse hundido 32%»; width=.72\linewidth → cambiar a \linewidth)
def fig_korv_prima_oferta(refresh: bool = False) -> None:
    """A2-KORV. La carrera de Katz–Murphy con lentes KORV (mazo A2).

    Panel izquierdo — OFERTA RELATIVA de calificados: empleo de 25 años y más
    con licenciatura o más (LNS12027662) dividido entre el empleo con
    bachillerato y sin universidad (LNS12027660), mensual desestacionalizado,
    1992→. Se multiplica por ≈2.4 en el periodo.

    Panel derecho — PRIMA POR CALIFICACIÓN: cociente de ingresos semanales
    medianos habituales de trabajadores de tiempo completo de 25 años y más,
    licenciatura o más (LEU0252918500Q) entre bachillerato sin universidad
    (LEU0252917300Q), trimestral, 2000→. Se mueve dentro de una banda
    estrecha (1.69–1.88) y termina donde empezó.

    El mensaje es la tensión que motiva KORV: con elasticidad de sustitución
    calificado/no calificado finita, una oferta relativa que casi se duplica
    debería hundir la prima. No la hunde ⇒ la demanda relativa de habilidad
    creció al menos al mismo ritmo. KORV atribuyen ese empuje al equipo
    barato, complementario de la calificación.

    Dibujo a ranura «ancha» (dos paneles A/B): valor final como etiqueta
    directa, referencia de 2000 y recesiones anotadas en NOTA. Sin título
    general ni nota de fuente.
    """
    emp_s = fred_series("LNS12027662", refresh=refresh)
    emp_u = fred_series("LNS12027660", refresh=refresh)
    oferta = (emp_s / emp_u).dropna()

    w_s = fred_series("LEU0252918500Q", refresh=refresh)
    w_u = fred_series("LEU0252917300Q", refresh=refresh)
    prima = (w_s / w_u).dropna()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"],
                                   layout="constrained")

    sombrear_recesiones(ax1, desde=oferta.index[0], refresh=refresh)
    ax1.plot(oferta.index, oferta.values, **{**S1, "linewidth": 1.4})
    ax1.axhline(1.0, color=NOTA, linestyle=(0, (1.5, 2.5)), linewidth=0.9,
                zorder=1)
    ax1.set_title("A. Oferta relativa de calificados")
    ax1.set_ylabel("Empleo calificado ÷ no calificado")
    ax1.annotate(f"{oferta.iloc[-1]:.2f}\n(×{oferta.iloc[-1] / oferta.iloc[0]:.1f})",
                 xy=(oferta.index[-1], float(oferta.iloc[-1])), xytext=(3, 0),
                 textcoords="offset points", color=TINTA, ha="left", va="center")
    ax1.annotate(f"{oferta.iloc[0]:.2f}", xy=(oferta.index[0], float(oferta.iloc[0])),
                 xytext=(2, -4), textcoords="offset points", color=TINTA,
                 ha="left", va="top")
    ax1.set_ylim(0.62, 2.06)
    ax1.annotate("sombras: recesiones", xy=(0.03, 0.96), xycoords="axes fraction",
                 color=NOTA, ha="left", va="top")
    ax1.set_xlim(oferta.index[0], pd.Timestamp("2033-01-01"))
    anios1 = pd.date_range("1995-01-01", "2026-01-01", freq="10YS")
    ax1.set_xticks(anios1, [str(t.year) for t in anios1])

    sombrear_recesiones(ax2, desde=prima.index[0], refresh=refresh)
    ax2.plot(prima.index, prima.values, **{**S1, "linewidth": 1.4})
    ax2.axhline(float(prima.iloc[0]), color=NOTA, linestyle=(0, (1.5, 2.5)),
                linewidth=0.9, zorder=1)
    ax2.set_title("B. Prima por calificación")
    ax2.set_ylabel("Salario calificado ÷ no calificado")
    ax2.set_ylim(1.55, 1.98)
    ax2.annotate(f"{prima.iloc[-1]:.2f}", xy=(prima.index[-1], float(prima.iloc[-1])),
                 xytext=(3, 0), textcoords="offset points", color=TINTA,
                 ha="left", va="center")
    ax2.annotate(f"referencia: nivel de {prima.index[0].year}, "
                 f"{prima.iloc[0]:.2f}",
                 xy=(0.03, 0.04), xycoords="axes fraction",
                 color=NOTA, va="bottom")
    ax2.set_xlim(prima.index[0], pd.Timestamp("2030-01-01"))
    anios2 = pd.date_range("2000-01-01", "2026-01-01", freq="10YS")
    ax2.set_xticks(anios2, [str(t.year) for t in anios2])
    guardar(fig, "fig_korv_prima_oferta.pdf")



# ===========================================================================
# Tanda 12 — mazo A6: mercados incompletos, heterogeneidad y HANK
# ===========================================================================
# El modelo de referencia con jornada flexible se resuelve en
# scripts/aiyagari_horas.py. Las figuras estacionarias comparten su equilibrio
# mediante a6_equilibrio_horas(). La caché A6_CACHE y aiyagari_a6() conservan
# el caso n=1 del cuaderno y de las aplicaciones con trabajo exógeno.
A6_PARAMS = dict(alpha=0.36, delta=0.08, beta=0.96, gamma=2.0,
                 rho=0.90, sigma=0.20, n_z=7, n_a=1000, a_max=100.0,
                 curv=3.0)
A6_HUGGETT = dict(n_a=800, a_min=-2.0, a_max=30.0, curv=2.0)
A6_CACHE = DATA / "a6_aiyagari_egm.npz"
A6_TRANSF = 0.10        # maná transitorio (en bienes) con el que se mide la PMC


def _a6_malla(n_a: int, a_min: float, a_max: float, curv: float) -> np.ndarray:
    """Malla de activos con los nodos apretados junto a la restricción:
    a_i = a_min + (a_max−a_min)·u_i^curv, con u equiespaciado en [0,1].
    La curvatura no es cosmética: toda la no linealidad de la política —y por
    tanto toda la variación de la PMC— vive en los primeros dos o tres puntos
    de ingreso, y una malla uniforme la promedia hasta hacerla desaparecer."""
    u = np.linspace(0.0, 1.0, int(n_a))
    return a_min + (a_max - a_min) * u ** float(curv)


def _a6_hogar(r: float, ingreso: np.ndarray, z: np.ndarray, P: np.ndarray,
              a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hogar por grillas endógenas + distribución estacionaria por lotería.
    Devuelve (c, a', mu), todos de forma (n_a, n_z) y con políticas CONTINUAS."""
    from puremacro import vfi
    sol = vfi.solve_egm(a, z, ingreso, P, beta=A6_PARAMS["beta"], r=r,
                        gamma=A6_PARAMS["gamma"])
    mu = np.asarray(vfi.lottery_distribution(sol.aprime, a, P), dtype=float)
    return (np.asarray(sol.c, dtype=float),
            np.asarray(sol.aprime, dtype=float), mu)


def _a6_biseccion(exceso, lo: float, hi: float, tol: float = 1e-8) -> float:
    """Bisección sobre r para una función de exceso de activos creciente."""
    f_lo, f_hi = exceso(lo), exceso(hi)
    if not (f_lo < 0.0 < f_hi):
        raise RuntimeError(f"intervalo mal puesto: Phi({lo})={f_lo}, "
                           f"Phi({hi})={f_hi}")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if exceso(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def aiyagari_a6(*, refresh: bool = False) -> dict:
    """Caso estacionario con jornada fija (Tauchen + EGM + lotería + bisección).

    Devuelve la malla de activos ``a``, la malla de log-productividad ``z``,
    las políticas continuas ``c`` = g_c(a,z) y ``ap`` = g_a(a,z) en NIVELES, la
    distribución estacionaria ``mu``(a,z) y los agregados (r, w, K, L, Y,
    Gini). Añade la r del Huggett de intercambio puro (oferta neta cero) con la
    MISMA calibración de preferencias y de riesgo, para el contraste del mazo.
    Resolver ambos toma ~10 s (medido con OMP_NUM_THREADS=2); la caché en NPZ
    evita repetirlo en cada figura.
    """
    if A6_CACHE.exists() and not refresh:
        d = np.load(A6_CACHE)
        return {k: (float(d[k]) if d[k].ndim == 0 else d[k]) for k in d.files}
    from puremacro import vfi

    p = A6_PARAMS
    z, P = vfi.tauchen(p["n_z"], p["rho"], p["sigma"], 3.0)
    z, P = np.asarray(z, dtype=float), np.asarray(P, dtype=float)
    L = float(np.asarray(vfi.markov_stationary(P), dtype=float) @ np.exp(z))
    a = _a6_malla(p["n_a"], 0.0, p["a_max"], p["curv"])
    r_max = 1.0 / p["beta"] - 1.0

    def precios(r):
        kl = (p["alpha"] / (r + p["delta"])) ** (1.0 / (1.0 - p["alpha"]))
        return (1.0 - p["alpha"]) * kl ** p["alpha"], kl * L   # (w, K^d)

    def exceso(r):
        w_r, kd = precios(r)
        _, _, mu_r = _a6_hogar(r, w_r * np.exp(z), z, P, a)
        return float((mu_r * a[:, None]).sum()) - kd

    r = _a6_biseccion(exceso, 1e-3, r_max - 1e-3)
    w, K = precios(r)
    c, ap, mu = _a6_hogar(r, w * np.exp(z), z, P, a)
    Y = K ** p["alpha"] * L ** (1.0 - p["alpha"])
    gini = vfi.lorenz_and_gini(mu, np.broadcast_to(a[:, None], mu.shape))[2]

    # Huggett: el MISMO hogar con salario unitario y oferta neta nula
    h = A6_HUGGETT
    ah = _a6_malla(h["n_a"], h["a_min"], h["a_max"], h["curv"])

    def exceso_hug(r_):
        _, _, mu_h = _a6_hogar(r_, np.exp(z), z, P, ah)
        return float((mu_h * ah[:, None]).sum())

    r_hug = _a6_biseccion(exceso_hug, -0.30, r_max - 1e-3)

    out = dict(a=a, z=z, ap=ap, c=c, mu=mu,
               r=float(r), w=float(w), K=float(K), L=float(L), Y=float(Y),
               gini=float(gini), r_huggett=float(r_hug))
    DATA.mkdir(exist_ok=True)
    np.savez(A6_CACHE, **out)
    print(f"  [resuelto] {A6_CACHE.name}: r={out['r']:.5f}, "
          f"K/Y={out['K']/out['Y']:.3f}, Gini={out['gini']:.4f}, "
          f"r_Huggett={out['r_huggett']:.5f}")
    return out


def _a6_pmc(sol: dict, T: float = A6_TRANSF) -> np.ndarray:
    """PMC(a,z): fracción de un maná transitorio de T bienes que se consume hoy.

    Un maná de T bienes hoy equivale a entregar T/(1+r) unidades extra de
    activo al comienzo del periodo, porque el activo rinde (1+r). Con la
    función de consumo CONTINUA c(a,z) que devuelve el EGM,

        PMC(a,z) = [ c(a + T/(1+r), z) − c(a,z) ] / T .

    Con jornada fija y a' invariante en el límite, el hogar consume íntegra
    una transferencia infinitesimal. Con jornada flexible puede reducir su
    ingreso laboral, de modo que la PMC depende también de la política de horas.
    T debe acompañar cada estimación porque se calcula una diferencia finita.
    """
    a, c, r = sol["a"], sol["c"], sol["r"]
    x = a + T / (1.0 + r)
    pmc = np.empty_like(c)
    for j in range(c.shape[1]):
        cj = c[:, j]
        cx = np.interp(x, a, cj)
        # np.interp aplana por arriba del último nodo: extrapolar con la
        # pendiente del último segmento.
        fuera = x > a[-1]
        if fuera.any():
            pend = (cj[-1] - cj[-2]) / (a[-1] - a[-2])
            cx[fuera] = cj[-1] + pend * (x[fuera] - a[-1])
        pmc[:, j] = (cx - cj) / T
    return pmc


def a6_estadisticos(sol: dict) -> dict:
    """Estadísticos del Aiyagari que el mazo A6 cita en el texto."""
    from scripts.aiyagari_horas import lorenz_riqueza

    a, mu, r = sol["a"], sol["mu"], sol["r"]
    masa_a = mu.sum(axis=1)
    pop, val, gini = lorenz_riqueza(a, masa_a)
    pmc = _a6_pmc(sol)
    ing_medio = sol["w"] * sol["L"]
    # Restringido = el que elige la esquina, g_a(a,z) = a_min. Es la definición
    # económica (nu > 0, Euler con desigualdad estricta), no "estar en a_min".
    restr = np.asarray(sol["ap"]) <= a[0] + 1e-9
    beta = sol.get("beta", A6_PARAMS["beta"])
    st = {
        "pop": pop, "val": val, "gini": float(gini),
        "share_b50": float(np.interp(0.50, pop, val)),
        "share_top10": 1.0 - float(np.interp(0.90, pop, val)),
        "share_top1": 1.0 - float(np.interp(0.99, pop, val)),
        "pmc_media": float((mu * pmc).sum()),
        "pmc_restringidos": float((mu * restr * pmc).sum() / (mu * restr).sum()),
        "pmc_libres": float((mu * ~restr * pmc).sum() / (mu * ~restr).sum()),
        "frac_restringidos": float((mu * restr).sum()),
        "frac_htm": float(mu[a <= ing_medio / 24.0].sum()),
        "r_perm": r / (1.0 + r),
        "kappa": 1.0 - (beta * (1.0 + r)) ** (1.0 / A6_PARAMS["gamma"]) / (1.0 + r),
        "mediana": float(a[np.searchsorted(np.cumsum(masa_a), 0.5)]),
        "media": float((masa_a * a).sum()),
        "KY": sol["K"] / sol["Y"],
        "r_autarquia": 1.0 / beta - 1.0,
    }
    return st


def dfa_riqueza(*, refresh: bool = False) -> tuple[dict, pd.Timestamp]:
    """Participaciones en la riqueza neta de los hogares de EUA (DFA de la Fed).

    Las cuatro series de las Distributional Financial Accounts vienen ya en
    PORCENTAJE de la riqueza neta total y suman 100 por construcción.
    """
    ids = {"top1": "WFRBST01134",     # percentil 99–100
           "p90_99": "WFRBSN09161",   # percentil 90–99
           "p50_90": "WFRBSN40188",   # percentil 50–90
           "b50": "WFRBSB50215"}      # mitad inferior
    # La lámina compara el mismo trimestre aun si se actualiza la caché.
    fecha = pd.Timestamp("2026-01-01")
    out = {k: float(fred_series(sid, refresh=refresh).loc[fecha]) for k, sid in ids.items()}
    return out, fecha


# ranura: media  usos: Slides06mav.tex (marco 5, «La riqueza observada está mucho más concentrada de lo que un solo activo puede generar»; columna 0.5)
@lru_cache(maxsize=1)
def a6_equilibrio_horas():
    """Equilibrio anual del mazo calibrado con datos de Estados Unidos."""
    from scripts.aiyagari_usa_a6 import resolver_usa
    return resolver_usa()


def fig_a6_lorenz_riqueza(refresh: bool = False) -> None:
    """Patrimonio, empleo y jornada en la SCF y dos economías estadounidenses.

    Los CSV de referencia se regeneran con scripts.colas_distribucion_a6.
    El JSON fiscal contiene la distribución y las decisiones de su propio equilibrio.
    """
    lorenz = pd.read_csv(DATA / "a6_lorenz_scf_participacion.csv")
    q = pd.read_csv(DATA / "a6_margenes_scf_participacion.csv")
    fiscal = json.loads((DATA / "a6_fisco_usa_participacion.json").read_text())
    rango = lorenz.rango.to_numpy()
    if not np.allclose(fiscal["lorenz"]["p"], rango):
        raise ValueError("Las curvas de Lorenz deben usar el mismo rango acumulado.")
    l_fiscal = np.asarray(fiscal["lorenz"]["fiscal"])
    e_fiscal = fiscal["empleo_por_quintil_pct"]
    h_fiscal = fiscal["horas_ocupados_por_quintil"]
    fig, (ax_l, ax_e, ax_h) = plt.subplots(1, 3, figsize=LAMINA["ancha"],
                                           layout="constrained")
    ax_l.plot([0, 100], [0, 100], color=NOTA, lw=.7, ls=":", zorder=1)
    for ax, x, datos, modelo, impuestos in (
        (ax_l, 100 * rango, 100 * lorenz.SCF, 100 * lorenz.modelo, 100 * l_fiscal),
        (ax_e, q.quintil, q.empleo_scf, q.empleo_modelo, e_fiscal),
        (ax_h, q.quintil, q.jornada_scf, q.jornada_modelo, h_fiscal),
    ):
        marker = None if ax is ax_l else "o"
        ax.plot(x, datos, color=TINTA, lw=1.7, marker=marker, ms=3.2, label="SCF 2022")
        ax.plot(x, modelo, color=NOTA, lw=1.6, marker=marker, mfc=FONDO, ms=3.2,
                ls="--", label="Sin impuestos")
        ax.plot(x, impuestos, color=TEXTO, lw=1.4, marker=None if ax is ax_l else "x",
                ms=3.6, ls="-.", label="Con impuestos")
    # El panel de empleo separa las tres series lo suficiente para rotularlas
    # directamente. En el panel de Lorenz, los dos modelos casi se tocan.
    for nombre, y, posicion, color in (
        ("SCF 2022", q.empleo_scf.iloc[3], (4.85, 86), TINTA),
        ("Sin\nimpuestos", q.empleo_modelo.iloc[3], (1.12, 66), NOTA),
        ("Con\nimpuestos", e_fiscal[3], (1.12, 52), TEXTO),
    ):
        ax_e.annotate(nombre, xy=(4, y), xytext=posicion,
                      ha="right" if nombre == "SCF 2022" else "left", va="center",
                      color=color, bbox=dict(facecolor=FONDO, edgecolor="none", pad=.2),
                      arrowprops=dict(arrowstyle="-", color=color, lw=.55))
    ax_l.set(xlabel="Hogares acumulados (%)", ylabel="Patrimonio acumulado (%)",
             title="A. Patrimonio neto", xlim=(0, 100), ylim=(-4, 102),
             xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
    ax_e.set(title="B. Empleo", ylabel="Adultos ocupados (%)")
    ax_h.set(title="C. Jornada", ylabel="Horas por ocupado")
    for ax in (ax_e, ax_h):
        ax.set_xticks(range(1, 6), ["Q1", "Q2", "Q3", "Q4", "Q5"])
        ax.set(xlim=(.8, 5.2), xlabel="Quintil de patrimonio")
    guardar(fig, "fig_a6_lorenz_riqueza.pdf")



# ranura: ancha  usos: Slides06mav.tex (marco 14, «Cada estado de productividad arrastra al hogar hacia su propia riqueza objetivo»; width=.80\linewidth → cambiar a \linewidth)
def fig_a6_politica_ahorro(refresh: bool = False) -> None:
    """Consumo, ahorro y horas de la misma solución con oferta laboral endógena."""
    sol = a6_equilibrio_horas()
    a = sol["a"]
    dominio = a <= 20.
    fig, ejes = plt.subplots(1, 3, figsize=LAMINA["ancha"], layout="constrained")
    series = ((0, S3, "baja"), (3, S2, "media"), (6, S1, "alta"))
    for ax, (campo, titulo, unidad) in zip(ejes, [
        ("c", "A. Consumo", "Bienes"),
        ("ap", "B. Activos elegidos", "Activos futuros  $a' $"),
        ("n", "C. Jornada", "Horas semanales"),
    ]):
        for j, estilo, etiqueta in series:
            y = sol[campo][:, j] * (80 if campo == "n" else 1)
            ax.plot(a[dominio], y[dominio], label=etiqueta, **estilo)
        ax.set(title=titulo, xlabel="Activos iniciales  $a$", ylabel=unidad, xlim=(0, 20))
        ax.set_xticks([0, 5, 10, 15, 20])
    ejes[0].plot(a[0], sol["c"][0, 0], marker="o", color=TINTA, ms=3,
                 zorder=5, clip_on=False)
    # La jornada separa mejor los tres estados que las curvas de consumo.
    for j, estilo, etiqueta in series:
        h = 80 * np.interp(20, a, sol["n"][:, j])
        ejes[2].text(20.5, h, etiqueta, va="center", color=estilo["color"])
    ejes[2].set_xlim(0, 28)
    ejes[1].plot([0, 20], [0, 20], color=SPINE, linestyle=":", linewidth=1.1)
    ejes[2].set_ylim(bottom=0)
    guardar(fig, "fig_a6_politica_ahorro.pdf")



# ranura: media  usos: Slides06mav.tex (marco 15, «La distribución estacionaria apila masa contra la restricción y se alarga a la derecha»; columna 0.55)
def fig_a6_distribucion_riqueza(refresh: bool = False) -> None:
    """A6-3. Distribución estacionaria de riqueza y masa en la restricción.

    Dibujo a ranura «media»: densidad en S1, masa puntual en a=0 aparte, la
    fracción restringida, la mediana y la media anotadas en NOTA con flecha
    corta (las verticales de cuerpo entero tapaban el texto a este tamaño).
    Sin título ni nota de fuente."""
    sol = a6_equilibrio_horas()
    st = a6_estadisticos(sol)
    a, mu = sol["a"], sol["mu"]
    masa = mu.sum(axis=1)

    amax, ancho = 30.0, 0.5
    bordes = np.arange(0.0, amax + ancho, ancho)
    interior = a > a[0] + 1e-9              # todo menos la masa puntual en a=0
    dens, _ = np.histogram(a[interior], bins=bordes, weights=masa[interior])
    dens = dens / ancho                     # densidad, no masa por celda
    centros = 0.5 * (bordes[:-1] + bordes[1:])

    alto = float(masa[0]) / ancho
    fig, ax = plt.subplots(figsize=LAMINA["media"], layout="constrained")
    ax.step(centros, dens, where="mid", **{**S1, "linewidth": 1.4}, zorder=5)
    ax.vlines(0.0, 0.0, alto, color=TINTA, lw=2.4, zorder=6)
    ax.plot([0.0], [alto], "o", ms=4.5, color=TINTA, ls="none", zorder=7)
    ax.set_xlim(-0.7, amax)
    tope = 1.18 * max(dens.max(), alto)
    ax.set_ylim(0.0, tope)

    ax.annotate(f"{100*masa[0]:.1f}% de los hogares\n"
                "comienza con $a=0$",
                xy=(0.0, alto), xytext=(2.6, 0.985 * tope),
                textcoords="data", color=NOTA, ha="left", va="top",
                arrowprops=FLECHA, zorder=8)
    # Mediana y media: un tramo punteado hasta la curva y la etiqueta con
    # flecha corta en la zona vacía de la derecha.
    en_curva = lambda x: float(np.interp(x, centros, dens))
    for x, txt, xt, yt in ((st["mediana"], f"mediana {st['mediana']:.1f}",
                            13.0, 0.54 * tope),
                           (st["media"], f"media {st['media']:.1f}",
                            16.5, 0.39 * tope)):
        ax.plot([x, x], [0.0, en_curva(x)], color=NOTA, ls=(0, (1.5, 2)),
                lw=0.9, zorder=3)
        ax.annotate(txt, xy=(x, en_curva(x)), xytext=(xt, yt),
                    textcoords="data", color=NOTA, ha="left", va="center",
                    arrowprops=FLECHA, zorder=8)
    ax.annotate(f"Gini {st['gini']:.2f}\ningreso laboral medio "
                f"{sol['w']*sol['L']:.2f}",
                xy=(0.97, 0.82), xycoords="axes fraction", color=NOTA,
                ha="right", va="top")

    ax.set_xlabel("Riqueza  $a$")
    ax.set_ylabel(r"Densidad de $\mu(a)$")
    guardar(fig, "fig_a6_distribucion_riqueza.pdf")


def _estilo_twinx(ax_r: plt.Axes) -> None:
    """Configura un eje secundario derecho coherente con el estilo B&N."""
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(SPINE)
    ax_r.tick_params(axis="y", colors=NOTA)
    ax_r.grid(False)


# ranura: ancha  usos: Slides06mav.tex (marco 15 / F37, «Transición de la distribución mediante el método de la lotería»)
def fig_a6_transicion_loteria(refresh: bool = False) -> None:
    """Distribución tras un cambio inicial de riqueza y productividad, con precios de equilibrio."""
    from scripts.aiyagari_transicion import transicion

    sol = a6_equilibrio_horas()
    a, mu_ss = sol["a"], sol["mu"]
    wa = np.exp(-0.5 * ((a / sol["K"] - 0.55) / 0.12) ** 2)
    wa[0] = 0.0
    wa /= wa.sum()
    wz = np.array([0.45, 0.30, 0.15, 0.10, 0.0, 0.0, 0.0])
    camino = transicion(sol, T=180, impulso=0, mu_inicial=np.outer(wa, wz),
                        guardar_distribucion=True)
    snapshots = camino["mu"]
    T_sim = 80
    a0_path = 100 * snapshots[:T_sim + 1, 0].sum(axis=1)
    K_path = camino["K"]
    a0_ss = 100 * mu_ss[0].sum()
    t_pico = int(np.argmax(a0_path))
    pico_a0 = a0_path[t_pico]
    print(f"K(0,15,80)={K_path[[0,15,80]]}; masa cero, pico en t={t_pico}: "
          f"{pico_a0:.3f}%, t=80: {a0_path[-1]:.3f}%; "
          f"r(0,15,80)={camino['r'][[0,15,80]]}; w(0,15,80)={camino['w'][[0,15,80]]}; "
          f"error K/L={camino['error_kl']:.2g}, bienes={abs(camino['bienes']).max():.2g}, "
          f"K terminal/K*-1={camino['K_fin']/sol['K']-1:.2g}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    x_max = 3 * sol["K"]
    mask = a <= x_max
    for t, estilo, x, texto in ((0, S3, .18*x_max, (.32*x_max, .22)),
                                (15, S1, .24*x_max, (.48*x_max, .68))):
        cdf = np.cumsum(snapshots[t].sum(axis=1))
        ax1.plot(a[mask], cdf[mask], **estilo)
        ax1.annotate(f"$t={t}$", xy=(x, np.interp(x, a, cdf)), xytext=texto, arrowprops=FLECHA)
    cdf_ss = np.cumsum(mu_ss.sum(axis=1))
    ax1.plot(a[mask], cdf_ss[mask], color=TINTA, ls=":", lw=1.5)
    ax1.annotate("Estacionaria", xy=(.70*x_max, np.interp(.70*x_max, a, cdf_ss)),
                 xytext=(.51*x_max, 0.47), arrowprops=FLECHA)
    ax1.set_xlim(-.02*x_max, x_max)
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_xlabel("Riqueza  $a$")
    ax1.set_ylabel("Proporción acumulada  $F_t(a)$")
    ax1.set_title(r"A. Convergencia de $F_t(a)$")

    # Panel B: Masa puntual en a=0 en el tiempo
    ts = np.arange(T_sim + 1)
    ax2.plot(ts, a0_path, **{**S1, "linewidth": 1.5}, zorder=4)
    ax2.axhline(a0_ss, color=S2["color"], ls="--", lw=1.0, zorder=2)
    ax2.plot(t_pico, pico_a0, "o", ms=3.4, color=TINTA)
    ax2.annotate(f"{pico_a0:.1f}% en $t={t_pico}$",
                 xy=(t_pico, pico_a0), xytext=(54, .67 * pico_a0), ha="center",
                 arrowprops=FLECHA)
    ax2.text(2.5, a0_ss + 0.2, f"EE del modelo: {a0_ss:.1f}%", color=NOTA)

    ax2.set_xlim(-1.5, 81.5)
    ax2.set_ylim(-0.3, 1.18 * pico_a0)
    ax2.set_xlabel("Período  $t$")
    ax2.set_ylabel(r"Hogares en $a=0$  (%)")
    ax2.set_title("B. Hogares sin activos")

    guardar(fig, "fig_a6_transicion_loteria.pdf")


# ranura: ancha  usos: Slides06mav.tex (marco 19 / F17, «Distribución conjunta estacionaria de riqueza y productividad»)
def fig_a6_distribucion_conjunta(refresh: bool = False) -> None:
    """A6-5. Distribución conjunta estacionaria mu(a,z) por productividad.

    Panel A: CDFs condicionales F(a | z_1), F(a | z_4) y F(a | z_7).
    Panel B: Masa restringida P(a=0 | z) en barras y riqueza media E[a | z].
    """
    sol = a6_equilibrio_horas()
    a = sol["a"]
    z = sol["z"]
    mu = sol["mu"]

    n_z = len(z)
    pz = mu.sum(axis=0)
    cond = mu / pz[None, :]
    p0 = 100.0 * cond[0, :]
    mean_a = (cond * a[:, None]).sum(axis=0)
    cdf = np.cumsum(cond, axis=0)

    print(
        "[fig_a6_distribucion_conjunta] "
        + ", ".join(
            f"z{k+1}(e={np.exp(z[k]):.2f}): P(a=0|z)={p0[k]:.2f}%, E[a|z]={mean_a[k]:.2f}"
            for k in range(n_z)
        )
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: CDFs condicionales para z_1, z_4, z_7
    mask = a <= 18.0
    ax1.plot(a[mask], cdf[mask, 0], **{**S1, "linewidth": 1.5}, zorder=5)
    ax1.plot(a[mask], cdf[mask, 3], **{**S2, "linewidth": 1.3}, zorder=4)
    ax1.plot(a[mask], cdf[mask, 6], **{**S3, "linewidth": 1.25}, zorder=3)
    ax1.plot([0.0], [p0[0] / 100.0], "o", ms=3.8, color=TINTA, zorder=6)

    ax1.annotate(f"{p0[0]:.1f}% en $a=0$",
                 xy=(0.0, p0[0] / 100.0), xytext=(6.5, 0.20),
                 textcoords="data", color=TINTA, ha="left", va="center",
                 arrowprops={**FLECHA, "shrinkB": 2})
    for j, nombre, muestra, texto in (
        (0, "bajo", 1.4, (0.7, 0.85)),
        (3, "medio", 2.8, (7.0, 0.65)),
        (6, "alto", 4.4, (9.8, 0.40)),
    ):
        ax1.annotate(f"$z_{j+1}$ ({nombre})",
                     xy=(muestra, np.interp(muestra, a, cdf[:, j])),
                     xytext=texto, arrowprops=FLECHA, va="center")

    ax1.set_xlim(-0.6, 18.0)
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_xlabel("Riqueza  $a$")
    ax1.set_ylabel(r"CDF condicional  $F(a \mid z_k)$")
    ax1.set_title(r"A. CDF condicional $F(a \mid z_k)$")

    # Panel B: P(a=0 | z) en barras (izq.) y E[a | z] en línea (der.)
    xs = np.arange(1, n_z + 1)
    bars = ax2.bar(xs, p0, width=0.58, color=BARRA_GRIS[2],
                   edgecolor=TINTA, linewidth=0.7, zorder=2)
    for k, b in enumerate(bars):
        h = b.get_height()
        if k in (0, 1, 2):
            txt = f"{h:.1f}%"
            ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.8, txt,
                     color=TINTA, ha="center", va="bottom")
        elif k in (4, 6):
            ax2.text(b.get_x() + b.get_width() / 2.0, 1.0, ("<0.01%" if h < .01 else f"{h:.1f}%"),
                     color=NOTA, ha="center", va="bottom")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"$z_{k}$" for k in xs])
    ax2.set_ylim(0.0, 1.16 * max(p0))
    ax2.set_xlabel("Estado de productividad  $z_k$")
    ax2.set_ylabel(r"Sin activos $P(a=0 \mid z_k)$  (%)")

    ax2_r = ax2.twinx()
    _estilo_twinx(ax2_r)
    ax2_r.plot(xs, mean_a, **{**S1, "linewidth": 1.4}, marker="o", ms=3.5, zorder=5)
    ax2_r.set_ylim(0.0, 1.35 * max(mean_a))
    ax2_r.set_ylabel(r"Riqueza media  $E[a \mid z_k]$")
    ax2_r.text(5.2, mean_a[4] + 1.8, r"$E[a \mid z_k]$", color=TINTA,
               ha="right", va="bottom")
    ax2_r.text(6.95, mean_a[-1] + 0.7, f"{mean_a[-1]:.1f}", color=TINTA, ha="right", va="bottom")

    ax2.set_title(r"B. Esquina $a=0$ y riqueza media")
    guardar(fig, "fig_a6_distribucion_conjunta.pdf")


def fig_a6_precautorio_horas(refresh: bool = False) -> None:
    """Tres elasticidades de Frisch, cada una anclada a las mismas metas laborales."""
    import json
    casos = json.loads((DATA / "a6_frisch_riesgo_empleo.json").read_text())
    fig, ejes = plt.subplots(1, 3, figsize=LAMINA["ancha"], layout="constrained")
    paneles = [("horas", 1, "Horas por adulto", "Horas semanales"),
               ("empleo", 100, r"Empleo por $\varphi$", "% de adultos"),
               ("r", 100, "Rendimiento neto", "% anual")]
    for eje, (variable, escala, titulo, unidad) in zip(ejes, paneles):
        eje.axvspan(0.117, 0.161, color="0.92", zorder=0)
        for caso, estilo, marca, gris in zip(casos, ["--", "-", ":"], ["s", "o", "^"],
                                              ["0.42", TINTA, "0.23"]):
            datos = caso["resultados"]
            eje.plot([fila["sigma"] for fila in datos], [escala * fila[variable] for fila in datos],
                     color=gris, linestyle=estilo, marker=marca, linewidth=1.1,
                     markerfacecolor="white", markersize=3.3)
            if variable == "empleo":
                eje.annotate(f"{caso['frisch']:g}",
                             (datos[0]["sigma"], escala * datos[0][variable]),
                             xytext=(-4, 0), textcoords="offset points",
                             ha="right", va="center", color=gris)
        eje.set_title(titulo)
        eje.set_xticks([0.07, 0.14, 0.22])
        eje.set_xlabel(r"Riesgo salarial $\sigma_\varepsilon$")
        eje.set_ylabel(unidad)
    ejes[1].set_xlim(left=0.006)
    guardar(fig, "fig_a6_precautorio_horas.pdf")


def fig_a6_distribucion_choques(refresh: bool = False) -> None:
    """Dos distribuciones con el mismo capital inicial bajo la misma senda de PTF."""
    from scripts.aiyagari_transicion import transicion

    ss = a6_equilibrio_horas()
    a, K = ss["a"], ss["K"]
    masa_z = ss["mu"].sum(axis=0)

    def masa_activo(valor):
        # El reparto entre dos nodos conserva el valor inicial exactamente.
        j = np.searchsorted(a, valor, side="right") - 1
        parte = (valor - a[j]) / (a[j + 1] - a[j])
        masa = np.zeros_like(a)
        masa[j:j + 2] = (1 - parte, parte)
        return masa

    igual = masa_activo(K)
    # Igualamos la riqueza media de cada quintil de la SCF, sujeto a a>=0.
    scf = pd.read_csv(DATA / "a6_scf2022_quintiles.csv", index_col="indicador")
    cuota = scf.loc["NETWORTH_orden_patrimonio_pct"].clip(lower=0).to_numpy()
    cuota = cuota / cuota.sum()
    concentrada = sum(.2 * masa_activo(5 * K * participacion) for participacion in cuota)
    fig, ejes = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    for masa, etiqueta, estilo in [(igual, "Igualitaria", S2), (concentrada, "Quintiles SCF", S1)]:
        assert np.isclose(a @ masa, K) and np.isclose(masa.sum(), 1)
        mu0 = np.outer(masa, masa_z)
        path = transicion(ss, T=180, impulso=-0.02, mu_inicial=mu0)
        control = transicion(ss, T=180, impulso=0.0, mu_inicial=mu0)
        efecto_c = 100 * (path["C"] / control["C"] - 1)
        print(f"{etiqueta}, consumo frente a control propio en t=0,1,20: {efecto_c[[0,1,20]]}; "
              f"control: K20={control['K'][20]:.6f}, error K/L={control['error_kl']:.2g}, "
              f"bienes={abs(control['bienes']).max():.2g}")
        print(f"{etiqueta}: K0={K:.6f}, K20={path['K'][20]:.6f}, C0={path['C'][0]:.6f}, "
              f"H0={path['H'][0]:.6f}, r0={path['r'][0]:.6f}, "
              f"error K/L={path['error_kl']:.2g}, bienes={abs(path['bienes']).max():.2g}, "
              f"K terminal/K*-1={path['K_fin']/K-1:.2g}")
        ejes[0].plot(path["K"][:41], label=etiqueta, **estilo)
        ejes[1].plot(efecto_c[:41], **estilo)
        ejes[0].annotate(etiqueta, xy=(10, path["K"][10]),
                         xytext=(12, 1 if etiqueta == "Quintiles SCF" else 7),
                         textcoords="offset points", va="bottom")
    for eje, ref, titulo, unidad in zip(
            ejes, (K, 0), ("Capital", "Consumo"),
            ("Unidades por hogar", "Cambio por la caída de PTF (%)")):
        eje.axhline(ref, color=SPINE, ls=":", lw=1)
        eje.set_title(titulo)
        eje.set_xlabel("Años desde la caída de PTF")
        eje.set_ylabel(unidad)
    guardar(fig, "fig_a6_distribucion_choques.pdf")


# ranura: completa  usos: Slides06mav.tex (apéndice A02 / F39, «HANK de dos activos: hogares wealthy HtM, PMC y anticipación»)
def fig_a6_dos_activos(refresh: bool = False) -> None:
    """A6-8. HANK de dos activos en espacio de secuencias (T=16).

    Panel A: Distribución marginal líquida vs ilíquida y fracciones P-HtM / W-HtM.
    Panel B: PMC líquida por tipo de hogar y promedio estacionario.
    Panel C: Respuesta anticipada del consumo J^{C,Y}_{t,4} a ingreso futuro en t=4.
    """
    from puremacro.models.hank_sequence_space import solve_two_asset_hank_sequence_space

    h2 = solve_two_asset_hank_sequence_space(T=16)
    assert h2.converged, "HANK dos activos no convergió"
    ss = h2.steady_state
    dist = np.asarray(h2.distribution, dtype=float)
    ag = np.asarray(h2.asset_grid, dtype=float)
    bg = np.asarray(h2.liquid_asset_grid, dtype=float)
    pol_a = np.asarray(h2.policy_a, dtype=float)
    pol_b = np.asarray(h2.policy_b, dtype=float)
    pol_c = np.asarray(h2.policy_c, dtype=float)

    mask_b0 = pol_b <= 1e-8
    mask_a0 = pol_a <= 1e-8
    p_htm_share = float(dist[mask_b0 & mask_a0].sum())
    w_htm_share = float(dist[mask_b0 & (~mask_a0)].sum())
    unc_share = float(dist[~mask_b0].sum())

    # Derivada forward discreta respecto al ingreso líquido disponible (1+r_b)*db
    db = np.diff(bg)
    mpc_grid = np.empty_like(pol_c)
    mpc_grid[:, :-1, :] = (pol_c[:, 1:, :] - pol_c[:, :-1, :]) / (
        (1.0 + float(h2.r_b_ss)) * db[None, :, None]
    )
    mpc_grid[:, -1, :] = mpc_grid[:, -2, :]
    mpc_p = float((dist[mask_b0 & mask_a0] * mpc_grid[mask_b0 & mask_a0]).sum() / p_htm_share)
    mpc_w = float((dist[mask_b0 & (~mask_a0)] * mpc_grid[mask_b0 & (~mask_a0)]).sum() / w_htm_share)
    mpc_u = float((dist[~mask_b0] * mpc_grid[~mask_b0]).sum() / unc_share)
    mpc_ss = float(ss["mpc"])

    j_col4 = np.asarray(h2.jacobian_c_y[:, 4], dtype=float)

    print(
        f"[fig_a6_dos_activos] beta={h2.beta:.3f}, r_b={100*h2.r_b_ss:.2f}%, "
        f"r_a={100*h2.r_a_ss:.2f}%, shares(P-HtM, W-HtM, Unc)=({100*p_htm_share:.1f}%, "
        f"{100*w_htm_share:.1f}%, {100*unc_share:.1f}%), HtM={100*float(ss['htm_share']):.1f}%, "
        f"MPC(P, W, U, avg)=({mpc_p:.3f}, {mpc_w:.3f}, {mpc_u:.3f}, {mpc_ss:.3f}), "
        f"J[0,4]={j_col4[0]:.4f}, J[4,4]={j_col4[4]:.4f}"
    )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=LAMINA["completa"], layout="constrained")

    # Panel A: CDFs marginales líquido b vs ilíquido a sobre [0, 10]
    cdf_b = np.cumsum(dist.sum(axis=(0, 2)))
    cdf_a = np.cumsum(dist.sum(axis=(1, 2)))
    mask_a = ag <= 10.2
    ax1.plot(bg, cdf_b, **{**S1, "linewidth": 1.5}, zorder=5)
    ax1.plot(ag[mask_a], cdf_a[mask_a], **{**S2, "linewidth": 1.4}, zorder=4)
    ax1.text(1.4, float(np.interp(1.4, bg, cdf_b)) + 0.04,
             f"Líquido $b$\n($\\bar B={ss['B']:.2f}$)",
             color=TINTA, ha="left", va="bottom")
    ax1.text(5.2, float(np.interp(5.2, ag, cdf_a)) - 0.06,
             f"Ilíquido $a$\n($\\bar A={ss['A']:.2f}$)",
             color=TEXTO, ha="left", va="top")
    ax1.text(
        9.7, 0.04,
        f"P-HtM: {100*p_htm_share:.1f}%\nW-HtM: {100*w_htm_share:.1f}%\n"
        f"HtM total: {100*float(ss['htm_share']):.1f}%",
        color=NOTA, ha="right", va="bottom",
    )
    ax1.set_xlim(-0.3, 10.2)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("Activos  ($b$ o $a$)")
    ax1.set_ylabel("CDF marginal")
    ax1.set_title("A. Activos y grupos")

    # Panel B: PMC líquida por tipo
    tipos = ["P-HtM", "W-HtM", "Resto"]
    vals_mpc = [mpc_p, mpc_w, mpc_u]
    bars = ax2.bar(
        np.arange(3), vals_mpc, width=0.58,
        color=[BARRA_GRIS[0], BARRA_GRIS[1], BARRA_GRIS[2]],
        edgecolor=TINTA, linewidth=0.7, zorder=3,
    )
    for b, val in zip(bars, vals_mpc):
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 0.025,
                 f"{val:.3f}", color=TINTA, ha="center", va="bottom")
    ax2.axhline(mpc_ss, color=S2["color"], ls="--", lw=1.1, zorder=4)
    ax2.annotate(f"media\n{mpc_ss:.3f}",
                 xy=(2.0, mpc_ss), xytext=(2.0, 0.45),
                 textcoords="data", color=TEXTO, ha="center", va="bottom",
                 arrowprops={**FLECHA, "shrinkB": 2})

    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(tipos)
    ax2.set_ylim(0.0, 1.16)
    ax2.set_ylabel("PMC líquida trimestral")
    ax2.set_title("B. PMC líquida")

    # Panel C: Anticipación J^{C,Y}_{t,4}
    ts_j = np.arange(len(j_col4))
    ax3.axvline(4.0, color=SPINE, ls=":", lw=1.0, zorder=2)
    ax3.plot(ts_j, j_col4, **{**S1, "linewidth": 1.4}, marker="o", ms=3.0, zorder=5)
    ax3.annotate(f"llegada $t=4$\n({j_col4[4]:.3f})",
                 xy=(4, j_col4[4]), xytext=(6.2, j_col4[4] - 0.008),
                 textcoords="data", color=TINTA, ha="left", va="center",
                 arrowprops={**FLECHA, "shrinkB": 2})
    ax3.annotate(f"anuncio $t=0$: {j_col4[0]:.3f}",
                 xy=(0, j_col4[0]), xytext=(1.2, 0.012),
                 textcoords="data", color=NOTA, ha="left", va="center",
                 arrowprops={**FLECHA, "shrinkB": 2})

    ax3.set_xlim(-0.6, 15.6)
    ax3.set_ylim(0.0, 0.125)
    ax3.set_xlabel("Período  $t$")
    ax3.set_ylabel(r"$J^{C,Y}_{t,4}$")
    ax3.set_title(r"C. Anticipación $J^{C,Y}_{t,4}$")

    guardar(fig, "fig_a6_dos_activos.pdf")


def fig_a6_transferencias_dos_activos(refresh: bool = False) -> None:
    """Trayectorias de equilibrio general, scripts.portafolio_ge_a6, por peso de gasto."""
    datos = pd.read_csv(DATA / "a6_dos_activos_trayectorias_ge.csv")
    programas = (
        ("Universal", "Universal", NOTA, ":", "^"),
        ("Q1 libre", "Q1, jornada libre", TEXTO, "--", "s"),
        ("Q1 completa", "Q1, jornada completa", TINTA, "-", "o"),
    )
    fig, ejes = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharex=True, layout="constrained")
    for eje, (variable, titulo) in zip(
        ejes, [("consumo", "Consumo"), ("ingreso_laboral", "Ingreso laboral")]
    ):
        serie = datos.pivot(index="t", columns="programa", values=variable)
        for nombre, etiqueta, color, linea, marca in programas:
            eje.plot(serie.index, serie[nombre], color=color, linestyle=linea,
                     marker=marca, markersize=3, linewidth=1.4, label=etiqueta)
        eje.axhline(0, color=SPINE, linewidth=0.7, zorder=0)
        eje.set_title(titulo, loc="left")
        eje.set_xlabel("Años desde el pago")
        eje.set_xticks([0, 2, 4, 6, 8, 10])
    ejes[0].set_ylabel("Cambio por peso transferido")
    consumo = datos.pivot(index="t", columns="programa", values="consumo")
    for nombre, texto, ancla, posicion in (
            ("Q1 completa", "Q1 completa", 1, (.47, .85)),
            ("Q1 libre", "Q1 libre", 0, (.52, .32)),
            ("Universal", "Universal", 0, (.48, .09))):
        ejes[0].annotate(texto, xy=(ancla, consumo.loc[ancla, nombre]), xytext=posicion,
                         textcoords="axes fraction", arrowprops=FLECHA)
    guardar(fig, "fig_a6_transferencias_dos_activos.pdf")


# ranura: ancha  usos: Slides06mav.tex (apéndice A03 / F40, «Gradiente transversal de liquidez en México, ENIGH 2022»)
def fig_a6_enigh_gradiente(refresh: bool = False) -> None:
    """A6-9. Gradiente transversal de gasto/ingreso y alimentos en México (ENIGH 2022).

    Lee el paquete offline puremacro/trade/_datafiles/enigh2022_household_policy.npz
    (N=90,102 hogares ponderados por factor de expansión) sin llamadas de red.
    """
    from scripts.tablas_scf_a6 import quintile_weights

    if not ENIGH_2022_NPZ.exists():
        raise RuntimeError(f"Falta archivo bundled de ENIGH 2022: {ENIGH_2022_NPZ}")
    with np.load(ENIGH_2022_NPZ) as d:
        w = np.asarray(d["factor"], dtype=float)
        y = np.asarray(d["ing_cor"], dtype=float)
        c = np.asarray(d["gasto_mon"], dtype=float)
        alim = np.asarray(d["alimentos"], dtype=float)

    pesos = quintile_weights(pd.DataFrame({"ing_cor": y, "WGT": w}), "ing_cor")
    cy_q = (pesos @ c) / (pesos @ y)
    alim_q = 100 * (pesos @ alim) / (pesos @ c)

    cy_tot = float(np.sum(w * c) / np.sum(w * y))
    print(
        f"[fig_a6_enigh_gradiente] N={len(y)}, sum(w)={w.sum():.0f}, "
        f"c/y Q1..Q5={np.round(cy_q, 3).tolist()}, total={cy_tot:.3f}, "
        f"alim/c(%) Q1..Q5={np.round(alim_q, 1).tolist()}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    qs = np.arange(5)
    etq_q = ["Q1", "Q2", "Q3", "Q4", "Q5"]

    # Panel A: Razón gasto / ingreso c/y por quintil
    bars1 = ax1.bar(qs, cy_q, width=0.58, color=BARRA_GRIS[1],
                    edgecolor=TINTA, linewidth=0.7, zorder=3)
    for b, val in zip(bars1, cy_q):
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.02,
                 f"{val:.3f}", color=TINTA, ha="center", va="bottom")
    ax1.axhline(cy_tot, color=S2["color"], ls="--", lw=1.0, zorder=2)
    ax1.annotate(f"Total\n{cy_tot:.3f}",
                 xy=(4.32, cy_tot), xytext=(3.95, 0.77),
                 textcoords="data", color=TEXTO, ha="center", va="bottom",
                 arrowprops={**FLECHA, "shrinkB": 2})

    ax1.set_xticks(qs)
    ax1.set_xticklabels(etq_q)
    ax1.set_ylim(0.0, 1.18)
    ax1.set_xlabel("Quintil de ingreso corriente")
    ax1.set_ylabel("Razón gasto / ingreso  $c/y$")
    ax1.set_title(r"A. Razón gasto / ingreso $c/y$")

    # Panel B: Alimentos / gasto (%)
    bars2 = ax2.bar(qs, alim_q, width=0.58, color=BARRA_GRIS[2],
                    edgecolor=TINTA, linewidth=0.7, zorder=3)
    for b, val in zip(bars2, alim_q):
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 1.2,
                 f"{val:.1f}%", color=TINTA, ha="center", va="bottom")

    ax2.set_xticks(qs)
    ax2.set_xticklabels(etq_q)
    ax2.set_ylim(0.0, 58.0)
    ax2.set_xlabel("Quintil de ingreso corriente")
    ax2.set_ylabel("Alimentos / gasto monetario  (%)")
    ax2.set_title("B. Alimentos / gasto monetario")

    guardar(fig, "fig_a6_enigh_gradiente.pdf")


# ranura: ancha  usos: Slides06mav.tex («¿Por qué la tasa queda por debajo de 1/beta - 1?»)
def fig_a6_equilibrio_r(refresh: bool = False) -> None:
    """A6-R. Tasa de equilibrio bajo mercados incompletos: hogares y países.

    Panel A: Curva de oferta agregada de activos A(r) frente a demanda de capital K^d(r)
    para tres niveles de riesgo idiosincrático (bajo, EE.UU., alto) y asíntota r = 1/beta - 1.
    Panel B: Dos economías con distinta cobertura de riesgo integradas en un mercado mundial de bonos:
    flujo neto hacia la economía con menor riesgo idiosincrático a la tasa común r* < 1/beta - 1.
    """
    datos = json.loads((DATA / "a6_equilibrio_r.json").read_text())
    r_pct = np.asarray(datos["r_pct"], dtype=float)
    r_bar = float(datos["r_completo_pct"])
    base = datos["curvas"]["0.1383"]
    bajo = datos["curvas"]["0.0700"]
    alto = datos["curvas"]["0.2200"]
    eq = datos["equilibrios"]
    mundo = datos["mundo_dos_paises"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: A(r) y Kd(r) con asíntota 1/beta - 1
    m_plot = np.asarray(base["K_s"]) <= 11.5
    m_bajo = np.asarray(bajo["K_s"]) <= 11.5
    m_alto = np.asarray(alto["K_s"]) <= 11.5
    ax1.plot(base["K_d"], r_pct, color=TEXTO, ls="-.", lw=1.4, zorder=3)
    ax1.plot(np.asarray(bajo["K_s"])[m_bajo], r_pct[m_bajo], **{**S3, "linewidth": 1.3}, zorder=4)
    ax1.plot(np.asarray(base["K_s"])[m_plot], r_pct[m_plot], **{**S1, "linewidth": 1.7}, zorder=6)
    ax1.plot(np.asarray(alto["K_s"])[m_alto], r_pct[m_alto], **{**S2, "linewidth": 1.4}, zorder=5)
    ax1.axhline(r_bar, color=SPINE, ls=":", lw=1.1, zorder=2)

    for key, sty in (("0.0700", S3), ("0.1383", S1), ("0.2200", S2)):
        ax1.plot([eq[key]["K"]], [eq[key]["r_pct"]], "o", ms=3.8, color=sty["color"], zorder=7)

    ax1.text(10.8, r_bar + 0.14, rf"$1/\beta - 1 = {r_bar:.2f}\%$",
             color=TINTA, ha="right", va="bottom")
    ax1.text(9.0, 2.35, r"Demanda $K^d(r)$", color=TEXTO, ha="right", va="bottom")
    ax1.annotate(f"EE.UU.\n$r^*={eq['0.1383']['r_pct']:.2f}\\%$",
                 xy=(eq["0.1383"]["K"], eq["0.1383"]["r_pct"]), xytext=(5.05, 6.75),
                 textcoords="data", color=TINTA, ha="left", va="center",
                 bbox=dict(facecolor=FONDO, edgecolor="none", pad=0.6),
                 arrowprops={**FLECHA, "shrinkB": 3})
    ax1.annotate("Riesgo bajo",
                 xy=(eq["0.0700"]["K"] - 0.15, eq["0.0700"]["r_pct"] + 0.04),
                 xytext=(0.35, 9.58), textcoords="data",
                 color=NOTA, ha="left", va="center",
                 arrowprops={**FLECHA, "shrinkB": 2})
    ax1.annotate("Riesgo alto\n" + rf"($r^*={eq['0.2200']['r_pct']:.2f}\%$)",
                 xy=(eq["0.2200"]["K"], eq["0.2200"]["r_pct"]), xytext=(6.65, 4.95),
                 textcoords="data", color=TEXTO, ha="left", va="center",
                 arrowprops={**FLECHA, "shrinkB": 3})

    ax1.set_xlim(0.0, 11.2)
    ax1.set_ylim(2.0, 10.1)
    ax1.set_xlabel(r"Activos / capital por adulto ($A$, $K$)")
    ax1.set_ylabel("Tasa real anual (%)")
    ax1.set_title("A. Hogares y asíntota en $1/\\beta - 1$")

    # Panel B: Dos países heterogéneos integrados en tasa común
    r_m = float(mundo["r_mundial_pct"])
    ax2.plot(np.asarray(bajo["K_s"])[m_bajo], r_pct[m_bajo], **{**S3, "linewidth": 1.3}, zorder=4)
    ax2.plot(np.asarray(alto["K_s"])[m_alto], r_pct[m_alto], **{**S2, "linewidth": 1.4}, zorder=4)
    ax2.plot(bajo["K_d"], r_pct, color=TEXTO, ls="-.", lw=1.2, zorder=3)
    ax2.axhline(r_bar, color=SPINE, ls=":", lw=1.0, zorder=2)
    ax2.axhline(r_m, color=TINTA, ls="-", lw=1.2, zorder=5)

    ax2.plot([mundo["K_bajo_riesgo"], mundo["K_alto_riesgo"]], [r_m, r_m],
             "o", ms=3.8, color=TINTA, zorder=7)
    ax2.plot([mundo["Kd_bajo_riesgo"]], [r_m], "s", ms=3.8, color=TEXTO, zorder=7)

    # Flecha horizontal bajo r_mundial mostrando ahorro externo neto (NFA > 0)
    ax2.annotate("", xy=(mundo["K_alto_riesgo"], r_m - 0.36),
                 xytext=(mundo["Kd_alto_riesgo"], r_m - 0.36),
                 arrowprops=dict(arrowstyle="<->", color=TINTA, lw=0.9))
    ax2.text(0.5 * (mundo["K_alto_riesgo"] + mundo["Kd_alto_riesgo"]), r_m - 0.50,
             rf"$\mathrm{{NFA}}_{{\mathrm{{alto}}}} = {mundo['nfa_alto_riesgo']:+.2f}$",
             color=TINTA, ha="center", va="top",
             bbox=dict(facecolor=FONDO, edgecolor="none", pad=0.6))

    ax2.text(11.05, r_m - 0.14, f"Tasa mundial\n$r^* = {r_m:.2f}\\%$",
             color=TINTA, ha="right", va="top")
    ax2.text(7.40, 5.15, "País menos\nasegurado\n(ahorra neto)", color=TEXTO, ha="left", va="center")
    ax2.annotate("País más asegurado (deuda)",
                 xy=(1.75, 8.83), xytext=(0.35, 9.58),
                 textcoords="data", color=NOTA, ha="left", va="center",
                 arrowprops={**FLECHA, "shrinkB": 2})

    ax2.set_xlim(0.0, 11.2)
    ax2.set_ylim(2.0, 10.1)
    ax2.set_xlabel(r"Activos / capital por adulto ($A$, $K$)")
    ax2.set_ylabel("Tasa real anual (%)")
    ax2.set_title("B. Países heterogéneos integrados")

    guardar(fig, "fig_a6_equilibrio_r.pdf")


# ranura: completa  usos: Slides06mav.tex («IRFs de Krusell–Smith frente al RBC»)
def fig_a6_ks_irfs(refresh: bool = False) -> None:
    """GIRFs anuales de Krusell–Smith, Cho–Cooley y el RBC con la misma PTF.

    Lee notebooks/data_curso/a6_ks_irfs.json (generado por scripts.irf_ks_participacion_a6).
    """
    datos = json.loads((DATA / "a6_ks_irfs.json").read_text())
    t = np.asarray(datos["t"], dtype=int)
    ha = datos["HA"]
    rbc = datos["RBC"]
    cho = pd.read_csv(DATA / "a6_cho_cooley_anual_irfs.csv").set_index("t").loc[t]

    paneles = [
        ("Y", "A. Producto ($Y$)", (0.1, 1.39)),
        ("C", "B. Consumo ($C_m$)", (0.0, 0.95)),
        ("I", "C. Inversión ($I$)", (-0.5, 6.6)),
        ("H", "D. Horas por adulto", (-0.30, 0.53)),
        ("E", "E. Empleo ($E$)", (-0.09, 0.38)),
        ("horas_ocupado", "F. Jornada ($H/E$)", (-0.24, 0.22)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=LAMINA["completa"], sharex=True, layout="constrained")
    for ax, (campo, titulo, ylim) in zip(axes.ravel(), paneles):
        y_ha = np.asarray(ha[campo], dtype=float)
        y_rbc = np.asarray(rbc[campo], dtype=float)
        ax.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
        ax.plot(t, y_ha, **{**S1, "linewidth": 1.6}, marker="o", ms=2.4, zorder=5)
        ax.plot(t, y_rbc, **{**S2, "linewidth": 1.35}, marker="s", ms=2.2, mfc=FONDO, zorder=4)
        ax.plot(t, cho[campo], **{**S3, "linewidth": 1.4}, marker="^", ms=2.8,
                mfc=FONDO, zorder=3)
        ax.set_title(titulo, loc="left")
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.4, 12.4)
        ax.set_xticks([0, 3, 6, 9, 12])

    axes[0, 0].set_ylabel("Cambio (%)")
    axes[1, 0].set_ylabel("Cambio (%)")
    for ax in axes[1]:
        ax.set_xlabel("Años desde el choque")

    # Etiquetas directas sin leyenda
    axes[0, 0].text(2.9, 1.15, "Cho–Cooley", color=TEXTO, ha="left", va="bottom")
    axes[1, 1].text(2.7, 0.25, "Krusell–Smith", color=TINTA, ha="left", va="bottom")
    axes[1, 1].text(6.0, -0.028, "RBC ($0$)", color=NOTA, ha="center", va="top")

    guardar(fig, "fig_a6_ks_irfs.pdf")


# ===========================================================================
# Tanda 10 — contabilidad del ciclo económico (mazo A4)
# ===========================================================================
# El panel de cuñas es un archivo LOCAL del curso
# (data_curso/wedges_panel_BGP_clean_nu2.csv): no hay descarga ni red. Copiado
# del repositorio de investigación el 7-ago-2026 para que el árbol del curso sea
# autocontenido (antes se buscaba fuera de MAV/ y rompía todo el script). Se verificó
# replicando la construcción columna a columna sobre EUA que
#   A        = Y / (K^{alpha_c} · H^{1-alpha_c})
#   tau_stat = MPL·H_disp / (psi_c · h^nu · (C/EMP)^sigma),  nu=2, sigma=1,
#              h = (H/EMP)/1152                     [error máx. 7.3e-15]
#   tau_dyn  = [(1/beta_c)(C_t/C_{t-1}) - (1-delta)] / MPK_t, delta=0.015,
#              normalizada a media 1 en 2000-2006   [error máx. 1.8e-3]
# De ahí tau_stat = MPL/MRS = 1/(1-tau_l) y, bajo la aproximación de cuña
# de inversión constante, tau_dyn = 1/(1+tau_x). Por eso el gráfico dibuja
# logA, -logS y +logD: así las tres series comparten orientación y una
# CAÍDA es siempre una fuerza contractiva.
# OJO notación: el panel usa desutilidad del trabajo psi·h^{1+nu}/(1+nu)
# (nu = inversa de la elasticidad de Frisch), no la curvatura del ocio del
# modelo de A4. Se declara en el pie de la figura.
PANEL_CUNAS = (DATA / "wedges_panel_BGP_clean_nu2.csv").resolve()
AGREGADOS_UE = ("EA20", "EU27", "EU27_2020")


def panel_cunas_bca(*, refresh: bool = False) -> pd.DataFrame:
    """Panel trimestral de cuñas medidas (Chari–Kehoe–McGrattan).

    Columnas devueltas: code, date, cunaA, cunaL, cunaX (puntos
    logarítmicos ×100, las tres con la misma orientación) y pib (100·log
    del PIB real). Deja una copia delgada en ``data_curso/`` para que el
    laboratorio se resuelva leyendo un CSV local con ``pd.read_csv``.
    """
    if not PANEL_CUNAS.exists():
        raise FileNotFoundError(f"falta el panel de cuñas: {PANEL_CUNAS}")
    d = pd.read_csv(PANEL_CUNAS,
                    usecols=["code", "qdate", "logA", "logS", "logD", "RGDP"])
    d = d[~d["code"].isin(AGREGADOS_UE)].copy()
    d["date"] = pd.to_datetime(d["qdate"], format="%d-%b-%Y")
    out = pd.DataFrame({
        "code": d["code"].to_numpy(),
        "date": d["date"].to_numpy(),
        "cunaA": 100.0 * d["logA"].to_numpy(),          # log A
        "cunaL": -100.0 * d["logS"].to_numpy(),         # log(1 − tau_l)
        "cunaX": 100.0 * d["logD"].to_numpy(),          # −log(1 + tau_x)
        "pib": 100.0 * np.log(d["RGDP"].to_numpy()),
    }).sort_values(["code", "date"]).reset_index(drop=True)
    DATA.mkdir(exist_ok=True)
    cache = DATA / "wedges_bca_slim.csv"
    if refresh or not cache.exists():
        out.to_csv(cache, index=False)
    return out


def etiquetas_finales_con_guia(ax, nombres=None, fontsize=7.5):
    """Une el final de cada curva a su rótulo cuando varios valores coinciden."""
    from matplotlib.transforms import offset_copy

    lineas = [linea for linea in ax.lines if not linea.get_label().startswith("_")]
    textos = etiquetar(ax, artistas=lineas, donde="fin", nombres=nombres, fontsize=fontsize,
                       dx=12, fuera=True, sep=1.22)
    antes_del_texto = offset_copy(ax.transData, fig=ax.figure, x=10, units="points")
    for linea, texto in zip(lineas, textos):
        ax.annotate("", xy=texto.xy, xycoords=antes_del_texto,
                    xytext=linea.get_xydata()[-1], textcoords="data", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=linea.get_color(),
                                    lw=.6, shrinkA=0, shrinkB=0))


# ranura: ancha  usos: Slides04mav.tex (cuñas de Estados Unidos y España en dos crisis)
def fig_bca_cunas_gr_covid(refresh: bool = False) -> None:
    """Cuñas por país y episodio, con una escala propia en cada panel."""
    d = panel_cunas_bca(refresh=refresh)
    faltan = {"USA", "ESP"} - set(d["code"])
    if faltan:
        raise RuntimeError(f"el panel de cuñas no trae {sorted(faltan)}")

    paises = (("USA", "EUA"), ("ESP", "España"))
    # (título, inicio, fin, base0, base1, sombra0, sombra1)
    episodios = (
        ("Gran Recesión", "2006-01-01", "2011-12-31",
         "2006-01-01", "2006-12-31", "2008-01-01", "2009-06-30"),
        ("COVID-19", "2018-01-01", "2022-12-31",
         "2019-01-01", "2019-12-31", "2020-01-01", "2020-06-30"),
    )
    series = (
        ("cunaA", "eficiencia", S1),
        ("cunaL", "trabajo", S2),
        ("cunaX", "inversión", S3),
    )

    fig, axes = plt.subplots(2, 2, figsize=LAMINA["ancha"])
    fig.subplots_adjust(left=.105, right=.865, top=.91, bottom=.10, hspace=.65, wspace=.32)
    for i, (code, nombre) in enumerate(paises):
        w = d[d["code"] == code].set_index("date")[["cunaA", "cunaL", "cunaX"]]
        # Media móvil centrada de 4 trimestres: el residuo de la Euler es
        # ruido casi puro a frecuencia trimestral y sin suavizar tapa a las
        # otras dos cuñas. Se declara en la lámina.
        ws = w.rolling(4, center=True, min_periods=2).mean()
        for j, (titulo, ini, fin, b0, b1, s0, s1) in enumerate(episodios):
            ax = axes[i][j]
            base = ws.loc[b0:b1].mean()
            s = ws.loc[ini:fin] - base
            ax.axvspan(pd.Timestamp(s0), pd.Timestamp(s1), color=RECESION,
                       zorder=0)
            ax.axhline(0.0, color=SPINE, lw=0.8, ls="-", zorder=2)
            for col, etiqueta, estilo in series:
                ax.plot(s.index, s[col], zorder=3, label=etiqueta,
                        **{**estilo, "linewidth": 1.3})
            ax.set_title(f"{nombre} · {titulo}", fontsize=9)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("Puntos log.", fontsize=8)
            anios = pd.date_range(ini, fin, freq="2YS")
            ax.set_xticks(anios, [str(t.year) for t in anios])
            ax.set_xlim(pd.Timestamp(ini), pd.Timestamp(fin))
            print(f"  [info] {code} {titulo}: "
                  + ", ".join(f"{c} ∈ [{float(s[c].min()):+.1f}, "
                              f"{float(s[c].max()):+.1f}]"
                              for c, _, _ in series))
    # La franja se fecha en el pie del mazo. Rotular fuera del panel despeja las curvas.
    for ax in axes[:, -1]:
        etiquetas_finales_con_guia(ax, fontsize=7.3)
    guardar(fig, "fig_bca_cunas_gr_covid.pdf")



# ===========================================================================
# main
# ===========================================================================
# ===========================================================================
# Tanda 12 — el cierre nominal del mazo B2 (rigidez de precios e inflación)
# ===========================================================================

_MES_ES = {1: "ene.", 2: "feb.", 3: "mar.", 4: "abr.", 5: "may.", 6: "jun.",
           7: "jul.", 8: "ago.", 9: "sep.", 10: "oct.", 11: "nov.", 12: "dic."}


def _mes(t) -> str:
    """'2022-06-01' -> 'jun. 2022' (matplotlib no localiza los meses)."""
    t = pd.Timestamp(t)
    return f"{_MES_ES[t.month]} {t.year}"



# ranura: ancha  usos: Slides08mav.tex (marco 15, «2021--2023: el precio subió 9% en EUA y 8.7% en México, y las tasas llegaron después»; width=.62\linewidth → cambiar a \linewidth); también Slides03 (marco 32, columna 0.5)
def fig_inflacion_2021_eua_mex(refresh: bool = False) -> None:
    """43. Inflación general y subyacente + tasa de política: EUA y México.

    EUA: CPIAUCSL y CPILFESL (variación anual, calculada aquí) con FEDFUNDS.
    México: la MEI de la OCDE en FRED trae la variación anual ya construida
    (CPALTT01MXM659N general, CPGRLE01MXM659N excluyendo alimentos y
    energía), pero DEJÓ DE ACTUALIZARSE en jul. 2024: la nota lo declara y
    el panel marca el final de las series de precios. Como tasa de política
    de México se usa la interbancaria a 3 meses (IR3TIB01MXM156N), proxy
    declarada de la tasa objetivo (FRED no publica la objetivo de Banxico).

    Dibujo a ranura «ancha» (dos paneles A/B con eje y compartido): las tres
    series con etiqueta directa puesta a mano (se trenzan demasiado para el
    etiquetado automático), el pico y el despegue de la tasa en NOTA. Sin
    leyenda, título general ni nota de fuente.
    """
    ini = "2015-01-01"
    cpi = fred_series("CPIAUCSL", refresh=refresh)
    core = fred_series("CPILFESL", refresh=refresh)
    infl_us = (100.0 * (cpi / cpi.shift(12) - 1.0)).loc[ini:].dropna()
    core_us = (100.0 * (core / core.shift(12) - 1.0)).loc[ini:].dropna()
    ff = fred_series("FEDFUNDS", refresh=refresh).loc[ini:].dropna()

    infl_mx = fred_series("CPALTT01MXM659N", refresh=refresh).loc[ini:].dropna()
    core_mx = fred_series("CPGRLE01MXM659N", refresh=refresh).loc[ini:].dropna()
    tiie = fred_series("IR3TIB01MXM156N", refresh=refresh).loc[ini:].dropna()

    def _inicio_ciclo(tasa: pd.Series) -> pd.Timestamp:
        """Primer mes desde 2021 con un alza trimestral de la tasa >= 25 pb.

        Criterio mecánico y declarado: evita cualquier fecha "de memoria"
        sobre las decisiones de los bancos centrales.
        """
        d3 = (tasa - tasa.shift(3)).loc["2021-01-01":]
        return d3[d3 >= 0.25].index[0]

    fin = max(infl_us.index.max(), ff.index.max(), tiie.index.max())
    ini_us, ini_mx = _inicio_ciclo(ff), _inicio_ciclo(tiie)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharey=True,
                                   layout="constrained")
    sombrear_recesiones(ax1, desde=pd.Timestamp(ini), hasta=fin,
                        refresh=refresh)
    sombrear_recesiones_mex(ax2)

    def _panel(ax, general, subyacente, tasa):
        ax.axhline(0.0, color=SPINE, lw=0.8, ls="-")
        ax.plot(general.index, general.values, **{**S1, "linewidth": 1.4})
        ax.plot(subyacente.index, subyacente.values, **{**S2, "linewidth": 1.4})
        ax.plot(tasa.index, tasa.values, **{**S3, "linewidth": 1.3})
        k = general.idxmax()
        ax.plot([k], [float(general.loc[k])], marker="o", ms=4, color=TINTA,
                ls="none", zorder=5)
        # El pico nombra la serie general (el punto está sobre ella).
        ax.annotate(f"general: pico {float(general.loc[k]):.1f}%\n({_mes(k)})",
                    xy=(k, float(general.loc[k])), xytext=(-6, 12),
                    textcoords="offset points", color=NOTA, ha="right",
                    va="bottom", arrowprops=FLECHA)
        return k, float(general.loc[k])

    def _despegue(ax, tasa, k) -> None:
        """Marcador cuadrado sobre la tasa el mes del despegue; el mes va en
        NOTA bajo la línea de cero, con flecha al marcador."""
        ax.plot([k], [float(tasa.loc[k])], marker="s", ms=4.5, mfc=FONDO,
                mew=1.2, color=TINTA, ls="none", zorder=5)
        ax.annotate(f"despegue: {_mes(k)}", xy=(k, float(tasa.loc[k])),
                    xytext=(k, -0.45), textcoords="data", color=NOTA,
                    ha="center", va="top", arrowprops=FLECHA)

    k_us, v_us = _panel(ax1, infl_us, core_us, ff)
    _despegue(ax1, ff, ini_us)
    # Etiquetas a mano (las series se trenzan): subyacente sobre su tramo
    # de 2015–16 con flecha corta; fondos federales sobre su meseta de 2023–24.
    t = pd.Timestamp("2016-04-01")
    ax1.annotate("subyacente", xy=(t, float(core_us.asof(t))),
                 xytext=(pd.Timestamp("2015-02-01"), 2.95), textcoords="data",
                 color=S2["color"], ha="left", va="bottom", arrowprops=FLECHA)
    ax1.annotate("fondos\nfederales", xy=(pd.Timestamp("2025-02-01"), 5.9),
                 xycoords="data", color=NOTA, ha="center", va="bottom")
    ax1.annotate("sombras: recesiones", xy=(0.03, 0.97),
                 xycoords="axes fraction", color=NOTA, ha="left", va="top")
    ax1.set_title("A. Estados Unidos")
    ax1.set_ylabel("% anual")

    k_mx, v_mx = _panel(ax2, infl_mx, core_mx, tiie)
    _despegue(ax2, tiie, ini_mx)
    t = pd.Timestamp("2018-07-01")
    ax2.annotate("subyacente", xy=(t, float(core_mx.asof(t))),
                 xytext=(pd.Timestamp("2016-01-01"), 1.4), textcoords="data",
                 color=S2["color"], ha="left", va="bottom", arrowprops=FLECHA)
    ax2.annotate("interbancaria 3 m", xy=(0.98, 0.86), xycoords="axes fraction",
                 color=NOTA, ha="right", va="bottom")
    fin_mx = infl_mx.index.max()
    ax2.axvline(fin_mx, color=SPINE, lw=0.8, linestyle=(0, (2, 2)))
    ax2.annotate(f"precios hasta {_mes(fin_mx)}", xy=(fin_mx, 0.15),
                 xytext=(4, 0), textcoords="offset points", color=NOTA,
                 ha="left", va="bottom", rotation=90, rotation_mode="anchor")
    ax2.set_title("B. México")

    anhos = pd.date_range("2015-01-01", "2027-01-01", freq="3YS")
    for ax in (ax1, ax2):
        ax.set_xticks(anhos, [str(a.year) for a in anhos])
        ax.set_xlim(pd.Timestamp(ini), fin + pd.Timedelta(days=200))
        ax.set_ylim(-1.6, 14.6)

    meses = round((ini_us - ini_mx).days / 30.44)
    guardar(fig, "fig_inflacion_2021_eua_mex.pdf")
    print(f"  [dato] pico EUA general {v_us:.2f}% en {k_us:%Y-%m}; "
          f"subyacente {core_us.max():.2f}% en {core_us.idxmax():%Y-%m}; "
          f"FEDFUNDS máx {ff.max():.2f}%")
    print(f"  [dato] pico MEX general {v_mx:.2f}% en {k_mx:%Y-%m}; "
          f"subyacente {core_mx.max():.2f}% en {core_mx.idxmax():%Y-%m}; "
          f"interbancaria 3m máx {tiie.max():.2f}% en {tiie.idxmax():%Y-%m}")
    print(f"  [dato] inicio del ciclo alcista (Delta_3m >= 25 pb): "
          f"EUA {ini_us:%Y-%m} (inflación {float(infl_us.loc[ini_us]):.1f}%), "
          f"MEX {ini_mx:%Y-%m} (inflación {float(infl_mx.loc[ini_mx]):.1f}%); "
          f"México se adelantó {meses} meses")


# ===========================================================================
# Tanda 13 — revisión integrada B1 (Slides 07), A4 (Slides 04) y B2 (Slides 08)
# ===========================================================================
def _fernald_completo() -> pd.DataFrame:
    """Lee el libro congelado quarterly_tfp.xlsx sin escribir caché adicional."""
    xlsx = DATA / "quarterly_tfp.xlsx"
    if not xlsx.exists():
        raise FileNotFoundError(f"Falta {xlsx} en el paquete congelado.")
    raw = pd.read_excel(xlsx, sheet_name="quarterly", header=1)
    raw = raw[raw["date"].astype(str).str.match(r"^\d{4}:Q[1-4]$", na=False)].copy()
    per = pd.PeriodIndex(raw["date"].str.replace(":", "", regex=False), freq="Q")
    cols = ["dtfp", "dutil", "dtfp_util", "dY", "dhours"]
    out = raw[cols].apply(pd.to_numeric, errors="coerce").copy()
    out.insert(0, "date", per.to_timestamp(how="start"))
    return out.dropna(subset=["dtfp", "dutil", "dtfp_util", "dY"]).set_index("date").sort_index()


def _etiquetar_finales_float(ax, curvas_meta: list[tuple[np.ndarray, np.ndarray, str, str]],
                             *, x_pad: float = 0.25) -> None:
    """Fan de etiquetas al extremo derecho para ejes horizontales numéricos."""
    from matplotlib.font_manager import FontProperties
    fig = ax.figure
    fig.canvas.draw()
    fs = FontProperties(size=plt.rcParams["font.size"]).get_size_in_points()
    px = fs * fig.dpi / 72.0
    tr = ax.transData
    puntos = [(float(x[-1]), float(y[-1])) for x, y, _, _ in curvas_meta]
    ys_px = np.array([tr.transform(p)[1] for p in puntos])
    orden = np.argsort(ys_px)
    minsep = 1.15 * px
    ylab = ys_px.copy()
    for _ in range(60):
        mov = False
        for i, j in zip(orden[:-1], orden[1:]):
            if ylab[j] - ylab[i] < minsep:
                d = 0.5 * (minsep - (ylab[j] - ylab[i]))
                ylab[i] -= d
                ylab[j] += d
                mov = True
        if not mov:
            break
    y0 = tr.transform((puntos[0][0], ax.get_ylim()[0]))[1] + 0.5 * px
    y1 = tr.transform((puntos[0][0], ax.get_ylim()[1]))[1] - 0.5 * px
    if ylab.min() < y0:
        ylab += y0 - ylab.min()
    if ylab.max() > y1:
        ylab -= ylab.max() - y1
    halo = _halo(FONDO, lw=2.5)
    for (x, y, lab, col), (xe, ye), yl, ye_px in zip(curvas_meta, puntos, ylab, ys_px):
        dy_pts = (yl - ye_px) * 72.0 / fig.dpi
        t = ax.annotate(
            lab, xy=(xe, ye), xytext=(xe + x_pad, ye),
            xycoords="data", textcoords="data", ha="left", va="center",
            color=col, annotation_clip=False, zorder=6,
        )
        # Re-anclar verticalmente en puntos desplazados para que nunca solape
        t.remove()
        t = ax.annotate(
            lab, xy=(xe, ye), xytext=(6.0, dy_pts),
            textcoords="offset points", ha="left", va="center",
            color=col, annotation_clip=False, zorder=6,
            arrowprops=dict(arrowstyle="-", color=SPINE, lw=0.6,
                            shrinkA=0.0, shrinkB=1.5, relpos=(0.0, 0.5)),
        )
        t.set_path_effects(halo)


# ranura: ancha  usos: Slides07mav.tex (marco F28, Basu-Fernald-Kimball)
def fig_b1_tfp_util_bfk(refresh: bool = False) -> None:
    """B1-U. PTF cruda vs. ajustada por utilización (Fernald, 1947Q2–2019Q4).

    Panel A: correlaciones cíclicas de dtfp, dutil y dtfp_util con ΔY y ΔH.
    Panel B: índice acumulado 100·log (base 2007T4=0) en torno a 2008–2009.
    """
    df = _fernald_completo().loc[:"2019-12-31"]
    err = float((df["dtfp"] - (df["dtfp_util"] + df["dutil"])).abs().max())
    if err > 1e-8:
        raise RuntimeError(f"Identidad BFK rota en quarterly_tfp.xlsx: max|err|={err}")

    cy = [float(df[c].corr(df["dY"])) for c in ("dtfp", "dutil", "dtfp_util")]
    ch = [float(df[c].corr(df["dhours"])) for c in ("dtfp", "dutil", "dtfp_util")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    ypos = np.array([4.6, 3.8, 3.0, 1.6, 0.8, 0.0])
    vals = np.array([cy[0], cy[1], cy[2], ch[0], ch[1], ch[2]])
    cols = [BARRA_GRIS[0], BARRA_GRIS[2], FONDO, BARRA_GRIS[0], BARRA_GRIS[2], FONDO]
    hats = ["", "//", "", "", "//", ""]
    ecols = [FONDO, FONDO, TINTA, FONDO, FONDO, TINTA]
    bars = ax1.barh(ypos, vals, height=0.62, color=cols, edgecolor=ecols, lw=0.9, zorder=3)
    for b, h in zip(bars, hats):
        if h:
            b.set_hatch(h)
    ax1.axvline(0.0, color=SPINE, lw=0.9, zorder=2)
    ax1.axhline(2.3, color=REJILLA, lw=0.8, ls=":", zorder=1)
    ax1.set_yticks(ypos, ["PTF cruda", "Utilización", "PTF ajust.",
                          "PTF cruda", "Utilización", "PTF ajust."])
    ax1.grid(axis="y", visible=False)
    halo = _halo(FONDO)
    for y_i, v_i in zip(ypos, vals):
        pos_side = v_i >= 0.0
        t = ax1.annotate(
            menos(f"{v_i:+.2f}"), xy=(v_i, y_i),
            xytext=(3 if pos_side else -3, 0), textcoords="offset points",
            ha="left" if pos_side else "right", va="center", color=TEXTO, zorder=5,
        )
        t.set_path_effects(halo)
    ax1.annotate("corr(·, ΔY)", xy=(1.04, 4.92), xycoords=("data", "data"),
                 ha="right", va="bottom", color=NOTA)
    ax1.annotate("corr(·, ΔH)", xy=(1.04, 1.92), xycoords=("data", "data"),
                 ha="right", va="bottom", color=NOTA)
    ax1.set_xlim(-0.78, 1.10)
    ax1.set_ylim(-0.6, 5.28)
    ax1.set_xlabel("Correlación (1947T2–2019T4)")
    ax1.set_title("A. PTF y ajuste por utilización")

    ep = df.loc["2006-01-01":"2011-12-31"].copy()
    idx_base = pd.Timestamp("2007-10-01")
    cum = ep[["dtfp", "dtfp_util", "dutil"]].cumsum() / 4.0
    cum = cum.sub(cum.loc[idx_base], axis=1)
    xs = cum.index.year + (cum.index.month - 1) / 12.0
    ax2.axvspan(2007.92, 2009.42, color=RECESION, zorder=0)
    ax2.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    escala = plt.rcParams["lines.linewidth"] / 2.0
    l1, = ax2.plot(xs, cum["dtfp"], **{**S1, "linewidth": S1["linewidth"] * escala}, zorder=4)
    l2, = ax2.plot(xs, cum["dtfp_util"], **{**S2, "linewidth": S2["linewidth"] * escala}, zorder=4)
    l3, = ax2.plot(xs, cum["dutil"], **{**S3, "linewidth": S3["linewidth"] * escala}, zorder=3)
    t_r = ax2.annotate("recesión", xy=(2008.67, 2.75), ha="center", va="bottom", color=NOTA)
    t_r.set_path_effects(halo)
    ax2.set_xlim(2006.0, 2014.3)
    ax2.set_xticks([2006, 2008, 2010, 2012])
    ax2.set_ylabel("100·log (2007T4 = 0)")
    ax2.set_xlabel("Año")
    ax2.set_title("B. Descomposición, 2006–2011")
    _etiquetar_finales_float(ax2, [
        (xs.to_numpy(), cum["dtfp"].to_numpy(), "PTF cruda", TINTA),
        (xs.to_numpy(), cum["dtfp_util"].to_numpy(), "PTF ajust.", TEXTO),
        (xs.to_numpy(), cum["dutil"].to_numpy(), "Utilización", NOTA),
    ])

    guardar(fig, "fig_b1_tfp_util_bfk.pdf")
    print(f"  [dato] BFK 1947T2-2019T4 (N={len(df)}): corr(dtfp,dY)={cy[0]:.3f}, "
          f"corr(dutil,dY)={cy[1]:.3f}, corr(dtfp_util,dY)={cy[2]:.3f}; "
          f"corr(·,dH)=({ch[0]:+.3f}, {ch[1]:+.3f}, {ch[2]:+.3f}); "
          f"2009T2 acum (dtfp={cum.loc['2009-04-01','dtfp']:+.2f}, "
          f"util={cum.loc['2009-04-01','dutil']:+.2f}, "
          f"adj={cum.loc['2009-04-01','dtfp_util']:+.2f})")


# ranura: ancha  usos: Slides07mav.tex (marco F48, sección cruzada SOE 48 países)
def fig_b1_soe_cross_country_nx(refresh: bool = False) -> None:
    """B1-SOE. Volatilidad relativa del consumo y ciclicidad de TB/Y (48 países).

    Usa qna_gasto.csv (1995–2019, pre-HP(1600), ddof=1): series reales
    deflactadas (gdp/gdp_defl, cons_hh/cons_hh_defl, inv/inv_defl) y
    TB/Y = 100·(exports − imports)/gdp. Clasificación AG/FMI: 18 EM y 30 AE.
    """
    from scripts.momentos_soe_b1 import momentos_paises

    d = momentos_paises().sort_values("rho").reset_index(drop=True)
    em_d = d[d["em"]]
    ae_d = d[~d["em"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    ax1.axhline(1.0, color=SPINE, lw=0.8, ls="--", zorder=1)
    ax1.axvline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax1.scatter(ae_d["rho"], ae_d["sc_sy"], s=20, facecolor=FONDO, edgecolor=NOTA,
                linewidth=0.9, zorder=3)
    ax1.scatter(em_d["rho"], em_d["sc_sy"], s=22, color=TINTA, zorder=4)
    halo = _halo(FONDO)
    etq_a = {
        "KOR": (5, 2, "left", "bottom"),
        "MEX": (5, -5, "left", "top"),
        "USA": (5, -4, "left", "top"),
        "ARG": (5, 3, "left", "bottom"),
        "CHL": (5, -4, "left", "top"),
        "DEU": (4, -3, "left", "top"),
        "CAN": (-4, 4, "right", "bottom"),
        "NOR": (4, 4, "left", "bottom"),
    }
    for cc, (dx, dy, ha, va) in etq_a.items():
        r = d[d["code"] == cc]
        if len(r):
            rx, ry = float(r["rho"].iloc[0]), float(r["sc_sy"].iloc[0])
            t = ax1.annotate(cc, xy=(rx, ry), xytext=(dx, dy),
                             textcoords="offset points", ha=ha, va=va,
                             color=TINTA if bool(r["em"].iloc[0]) else TEXTO, zorder=6)
            t.set_path_effects(halo)
    ax1.annotate(
        menos(f"EM (n={len(em_d)}): ● med ({em_d['rho'].median():+.2f}, {em_d['sc_sy'].median():.2f})\n"
              f"AE (n={len(ae_d)}): ○ med ({ae_d['rho'].median():+.2f}, {ae_d['sc_sy'].median():.2f})"),
        xy=(0.98, 0.97), xycoords="axes fraction", ha="right", va="top", color=NOTA,
    )
    ax1.set_xlim(-0.92, 0.98)
    ax1.set_ylim(0.25, 1.95)
    ax1.set_xlabel("corr(TB/Y, Y)")
    ax1.set_ylabel("σ(c) / σ(y)")
    ax1.set_title("A. Consumo vs. balanza")

    ranks = np.arange(1, len(d) + 1)
    from scripts.momentos_soe_b1 import empleo_vs_balanza

    d_e = empleo_vs_balanza()
    em_e = d_e[d_e["em"]]
    ae_e = d_e[~d_e["em"]]
    med_em_x = float(em_e["rho_tby"].median())
    med_em_y = float(em_e["se_sy"].median())
    med_ae_x = float(ae_e["rho_tby"].median())
    med_ae_y = float(ae_e["se_sy"].median())

    ax2.axhline(med_em_y, color=TINTA, lw=0.85, ls="--", zorder=2)
    ax2.axvline(med_em_x, color=TINTA, lw=0.85, ls="--", zorder=2)
    ax2.axhline(med_ae_y, color=NOTA, lw=0.85, ls=":", zorder=2)
    ax2.axvline(med_ae_x, color=NOTA, lw=0.85, ls=":", zorder=2)
    ax2.scatter(ae_e["rho_tby"], ae_e["se_sy"], s=19, facecolor=FONDO, edgecolor=NOTA,
                linewidth=0.9, zorder=3)
    ax2.scatter(em_e["rho_tby"], em_e["se_sy"], s=21, color=TINTA, zorder=4)
    etq_b = {
        "KOR": (-4, -7, "right", "top"),
        "USA": (5, -4, "left", "top"),
        "ESP": (5, 2, "left", "bottom"),
        "ZAF": (6, 0, "left", "center"),
        "MEX": (-5, -5, "right", "top"),
        "BRA": (-5, -4, "right", "top"),
        "CHL": (5, 4, "left", "bottom"),
        "DEU": (5, -4, "left", "top"),
        "NOR": (5, 4, "left", "bottom"),
    }
    for cc, (dx, dy, ha, va) in etq_b.items():
        r = d_e[d_e["code"] == cc]
        if len(r):
            rx, ry = float(r["rho_tby"].iloc[0]), float(r["se_sy"].iloc[0])
            t = ax2.annotate(cc, xy=(rx, ry), xytext=(dx, dy),
                             textcoords="offset points", ha=ha, va=va,
                             color=TINTA if bool(r["em"].iloc[0]) else TEXTO, zorder=6)
            t.set_path_effects(halo)
    ax2.annotate(
        menos(f"EM (n={len(em_e)}): ● ({med_em_x:+.2f}, {med_em_y:.2f})\n"
              f"AE (n={len(ae_e)}): ○ ({med_ae_x:+.2f}, {med_ae_y:.2f})"),
        xy=(0.98, 0.98), xycoords="axes fraction", ha="right", va="top", color=NOTA,
    ).set_path_effects(halo)
    ax2.set_xlim(-1.02, 0.70)
    ax2.set_ylim(0.20, 2.25)
    ax2.set_xlabel("corr(TB/Y, Y)")
    ax2.set_ylabel("σ(E) / σ(y)")
    ax2.set_title(f"B. Empleo ({len(d_e)} países)")

    guardar(fig, "fig_b1_soe_cross_country_nx.pdf")
    print(f"  [dato] SOE 48 países (1995-2019 HP ddof=1): EM N={len(em_d)} med sc/sy={em_d['sc_sy'].median():.3f} "
          f"med rho={em_d['rho'].median():+.3f}; AE N={len(ae_d)} med sc/sy={ae_d['sc_sy'].median():.3f} "
          f"med rho={ae_d['rho'].median():+.3f}; Emp N={len(d_e)} EM se/sy={med_em_y:.3f} AE se/sy={med_ae_y:.3f}")


# ranura: ancha  usos: Slides04mav.tex (marco P06, autocorrelograma y correlograma cruzado EUA)
def fig_a4_autocorrelograma_eua(refresh: bool = False) -> None:
    """A4-ACF. Autocorrelograma (k=1..12) y correlograma cruzado con Y (k=-6..+6), EUA.

    Series per cápita (GDPC1, PCECC96, GPDIC1, HOANBS / CNP16OV) y productividad
    por hora (OPHNFB), 1948T1–2019T4 (pre-COVID). Filtro de Hamilton (8,4)
    junto a referencia HP (λ=1600) del PIB.
    """
    y = fred_series("GDPC1", refresh=refresh)
    c = fred_series("PCECC96", refresh=refresh)
    inv = fred_series("GPDIC1", refresh=refresh)
    hrs = fred_series("HOANBS", refresh=refresh)
    pop = fred_series("CNP16OV", refresh=refresh).resample("QS").mean()
    prod = fred_series("OPHNFB", refresh=refresh)
    raw = pd.concat({
        "y": 100.0 * np.log(y / pop),
        "c": 100.0 * np.log(c / pop),
        "i": 100.0 * np.log(inv / pop),
        "h": 100.0 * np.log(hrs / pop),
        "p": 100.0 * np.log(prod),
    }, axis=1, sort=False).loc["1948-01-01":"2019-12-31"].dropna()

    ham = pd.DataFrame(
        {col: pd.Series(hamilton_filter(raw[col], 8, 4)[0], index=raw.index) for col in raw},
        index=raw.index,
    ).dropna()
    hp_y = pd.Series(hp_filter(raw["y"], 1600.0)[0], index=raw.index).loc[ham.index]

    lags = np.arange(1, 13)
    acf = {col: np.array([float(ham[col].autocorr(int(k))) for k in lags]) for col in ("y", "c", "i", "h")}
    acf_y_hp = np.array([float(hp_y.autocorr(int(k))) for k in lags])

    ks = np.arange(-6, 7)
    ccf = {
        col: np.array([float(ham[col].shift(-int(k)).corr(ham["y"])) for k in ks])
        for col in ("c", "i", "h", "p")
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    escala = plt.rcParams["lines.linewidth"] / 2.0
    halo = _halo(FONDO)

    ax1.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    ax1.plot(lags, acf["y"], marker="o", ms=2.6, **{**S1, "linewidth": S1["linewidth"] * escala}, zorder=4)
    ax1.plot(lags, acf["c"], **{**S2, "linewidth": S2["linewidth"] * escala}, zorder=3)
    ax1.plot(lags, acf["i"], **{**S3, "linewidth": S3["linewidth"] * escala}, zorder=3)
    ax1.plot(lags, acf["h"], **{**S4, "linewidth": S4["linewidth"] * escala}, zorder=3)
    ax1.plot(lags, acf_y_hp, color=NOTA, lw=1.0, ls=(0, (1.5, 2)), zorder=2)

    ax1.annotate("PIB (Ham.)", xy=(4, acf["y"][3]), xytext=(5.5, 0.72),
                 color=TINTA, ha="left", va="bottom", arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("Horas (h)", xy=(9, acf["h"][8]), xytext=(8.8, -0.44),
                 color=NOTA, ha="center", va="bottom", arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("PIB (HP)", xy=(4, acf_y_hp[3]), xytext=(3.6, -0.34),
                 color=NOTA, ha="center", va="top", arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate(f"ρ₁(y)={acf['y'][0]:.2f} (HP {acf_y_hp[0]:.2f})",
                 xy=(0.97, 0.96), xycoords="axes fraction", ha="right", va="top", color=NOTA)
    ax1.set_xticks([1, 4, 8, 12])
    ax1.set_ylim(-0.48, 1.05)
    ax1.set_xlabel("Rezago k (trimestres)")
    ax1.set_ylabel("Autocorrelación")
    ax1.set_title("A. Autocorrelograma ρ(xₜ, xₜ₋ₖ)")

    ax2.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    ax2.axvline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax2.plot(ks, ccf["c"], **{**S1, "linewidth": S1["linewidth"] * escala}, zorder=4)
    ax2.plot(ks, ccf["i"], **{**S2, "linewidth": S2["linewidth"] * escala}, zorder=3)
    ax2.plot(ks, ccf["h"], **{**S3, "linewidth": S3["linewidth"] * escala}, zorder=3)
    ax2.plot(ks, ccf["p"], **{**S4, "linewidth": S4["linewidth"] * escala}, zorder=4)
    _etiquetar_finales_float(ax2, [
        (ks.astype(float), ccf["c"], "c", TINTA),
        (ks.astype(float), ccf["i"], "i", TEXTO),
        (ks.astype(float), ccf["h"], "h", NOTA),
        (ks.astype(float), ccf["p"], "y/h", TEXTO),
    ])
    ax2.set_xticks([-6, -3, 0, 3, 6])
    ax2.set_xlim(-6.5, 8.6)
    ax2.set_ylim(-0.48, 1.05)
    ax2.set_xlabel("Adelanto/rezago k respecto a yₜ")
    ax2.set_ylabel("corr(xₜ₊ₖ, yₜ)")
    ax2.set_title("B. Correlograma cruzado")

    guardar(fig, "fig_a4_autocorrelograma_eua.pdf")
    print(f"  [dato] EUA ACF/CCF ({ham.index.min():%Y-%m}..{ham.index.max():%Y-%m}, N={len(ham)}): "
          f"acf1=(y:{acf['y'][0]:.3f}, c:{acf['c'][0]:.3f}, i:{acf['i'][0]:.3f}, h:{acf['h'][0]:.3f}, y_hp:{acf_y_hp[0]:.3f}); "
          f"corr(x,y) k=0: c={ccf['c'][6]:.3f}, i={ccf['i'][6]:.3f}, h={ccf['h'][6]:.3f}, p={ccf['p'][6]:.3f}, "
          f"p(k=-2)={ccf['p'][4]:.3f}")


# ranura: ancha  usos: Slides08mav.tex (marco P09, ciclicidad agregada de márgenes)
def fig_b2_margenes_paises(refresh: bool = False) -> None:
    """B2-M. Ciclicidad del inverso del labor share en 37 países (1995–2019).

    Proxy estándar de margen: ℳₜ ∝ 1/s_L = gdp_income / comp_emp (en tasas
    sobre ciclos de log PIB real gdp/gdp_defl). Compara filtro de Hamilton
    (8,4) frente a HP (λ=1600) sobre 37 economías de qna_renta.csv.
    """
    qr = pd.read_csv(DATA / "qna_renta.csv", parse_dates=["date"])
    g = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    rows = []
    for code, sub in qr.groupby("code"):
        s = sub.set_index("date").sort_index().loc["1995-01-01":"2019-12-31"]
        gg = g[g["code"] == code].set_index("date").sort_index().loc["1995-01-01":"2019-12-31"]
        req = s[["gdp_income", "comp_emp"]].join(gg[["gdp", "gdp_defl"]], how="inner").dropna()
        if len(req) < 40:
            continue
        ls = req["comp_emp"] / req["gdp_income"]
        yr = req["gdp"] / req["gdp_defl"]
        if (ls <= 0).any() or (yr <= 0).any():
            continue
        m_hp, _ = hp_filter(-100.0 * np.log(ls), 1600.0)
        y_hp, _ = hp_filter(100.0 * np.log(yr), 1600.0)
        m_ham = -pd.Series(hamilton_filter(100.0 * np.log(ls), 8, 4)[0], index=req.index).dropna()
        y_ham = pd.Series(hamilton_filter(100.0 * np.log(yr), 8, 4)[0], index=req.index).dropna()
        rows.append({
            "code": code, "n": len(req),
            "rho_hp": float(np.corrcoef(m_hp, y_hp)[0, 1]),
            "rho_ham": float(m_ham.corr(y_ham)),
        })
    d = pd.DataFrame(rows).sort_values("rho_ham").reset_index(drop=True)
    med_ham = float(d["rho_ham"].median())
    med_hp = float(d["rho_hp"].median())
    n_pos_both = int(((d["rho_ham"] > 0) & (d["rho_hp"] > 0)).sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    halo = _halo(FONDO)
    ax1.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    ax1.axvline(0.0, color=SPINE, lw=0.8, zorder=1)
    ax1.plot([-0.6, 0.95], [-0.6, 0.95], color=REJILLA, lw=0.9, ls=":", zorder=1)
    ax1.scatter(d["rho_ham"], d["rho_hp"], s=20, color=TINTA, zorder=3)
    etq = {
        "USA": (-4, 6, "right", "bottom"),
        "LVA": (5, -2, "left", "center"),
        "ESP": (-5, 5, "right", "bottom"),
        "GBR": (5, -5, "left", "top"),
        "ITA": (-5, 4, "right", "bottom"),
        "MEX": (-5, 4, "right", "bottom"),
        "JPN": (5, -5, "left", "top"),
        "DEU": (4, 4, "left", "bottom"),
        "NOR": (-5, 3, "right", "bottom"),
    }
    for cc, (dx, dy, ha, va) in etq.items():
        r = d[d["code"] == cc]
        if len(r):
            t = ax1.annotate(cc, xy=(float(r["rho_ham"].iloc[0]), float(r["rho_hp"].iloc[0])),
                             xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                             color=TEXTO, zorder=5)
            t.set_path_effects(halo)
    ax1.annotate(menos("− / −:\ncontracíclico"), xy=(0.04, 0.04),
                 xycoords="axes fraction", ha="left", va="bottom", color=NOTA)
    ax1.annotate(f"{n_pos_both}/{len(d)} procíclicos (+/+)", xy=(0.04, 0.96),
                 xycoords="axes fraction", ha="left", va="top", color=NOTA)
    ax1.set_xlim(-0.62, 0.96)
    ax1.set_ylim(-0.62, 0.96)
    ax1.set_xlabel("corr(ℳ̂, Ŷ), Hamilton (8,4)")
    ax1.set_ylabel("corr(ℳ̂, Ŷ), HP")
    ax1.set_title("A. Margen ≈ 1/s_L por filtro")

    rk = np.arange(1, len(d) + 1)
    ax2.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    ax2.plot(rk, d["rho_ham"], "o-", ms=2.6, lw=1.0, color=TINTA, zorder=4)
    ax2.scatter(rk, d["rho_hp"], s=16, marker="s", facecolor=FONDO, edgecolor=NOTA,
                linewidth=0.8, zorder=3)
    ax2.axhline(med_ham, color=TINTA, lw=0.8, ls="--", zorder=2)
    ax2.annotate(menos(f"med. Ham = {med_ham:+.2f}\nmed. HP  = {med_hp:+.2f}"),
                 xy=(0.04, 0.96), xycoords="axes fraction", ha="left", va="top", color=NOTA)
    for cc, (dx, dy, ha, va) in {
        "USA": (3, -7, "left", "top"),
        "MEX": (0, 8, "center", "bottom"),
        "JPN": (4, -6, "left", "top"),
        "DEU": (0, -8, "center", "top"),
    }.items():
        idx = d.index[d["code"] == cc]
        if len(idx):
            k = int(idx[0])
            t = ax2.annotate(cc, xy=(k + 1, float(d.loc[k, "rho_ham"])),
                             xytext=(dx, dy), textcoords="offset points",
                             ha=ha, va=va, color=TINTA, zorder=6)
            t.set_path_effects(halo)
    ax2.set_xlim(0, len(d) + 2)
    ax2.set_ylim(-0.62, 0.96)
    ax2.set_xlabel("Países ordenados (Hamilton)")
    ax2.set_ylabel("corr(ℳ̂, Ŷ)")
    ax2.set_title("B. Distribución en 37 países")

    guardar(fig, "fig_b2_margenes_paises.pdf")
    print(f"  [dato] Márgenes QNA ({len(d)} países, 1995-2019): med_ham={med_ham:+.3f}, "
          f"med_hp={med_hp:+.3f}, +/+={n_pos_both}/{len(d)}; "
          f"USA=({float(d.loc[d['code']=='USA','rho_ham'].iloc[0]):+.3f}, "
          f"{float(d.loc[d['code']=='USA','rho_hp'].iloc[0]):+.3f}); "
          f"MEX=({float(d.loc[d['code']=='MEX','rho_ham'].iloc[0]):+.3f}, "
          f"{float(d.loc[d['code']=='MEX','rho_hp'].iloc[0]):+.3f})")


# ranura: ancha  usos: Slides08mav.tex (marco P09 amarillo, inflación post-COVID y tasas)
def fig_b2_inflacion_paises(refresh: bool = False) -> None:
    """B2-I. Inflación anual del IPC y tasa de política post-COVID (2019–2026).

    Muestra seis economías de t01_monthly.csv.gz (BRA, CHL, MEX, GBR, USA, JPN)
    comparando la sincronía del pico inflacionario (2022–2023) con la rapidez
    y magnitud de la respuesta de tasas en emergentes frente a avanzados.
    """
    tm = pd.read_csv(DATA / "t01_monthly.csv.gz", parse_dates=["date"])
    paises = [
        ("BRA", {**S1, "linestyle": "-"}, TINTA),
        ("CHL", {**S2, "linestyle": "--"}, TEXTO),
        ("MEX", {**S3, "linestyle": "-."}, TINTA),
        ("GBR", {**S4, "linestyle": ":"}, TEXTO),
        ("USA", {**S1, "color": NOTA, "linestyle": "-"}, NOTA),
        ("JPN", {**S2, "color": NOTA, "linestyle": "--"}, NOTA),
    ]
    escala = plt.rcParams["lines.linewidth"] / 2.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharex=True, layout="constrained")
    curvas_a, curvas_b = [], []
    stats = []
    for cc, est, col_txt in paises:
        piv = (
            tm[(tm["code"] == cc) & (tm["variable"].isin(["cpi", "policy_rate"]))]
            .pivot_table(index="date", columns="variable", values="value")
            .sort_index()
        )
        inf = (100.0 * (piv["cpi"] / piv["cpi"].shift(12) - 1.0)).loc["2019-01-01":].dropna()
        pr = piv["policy_rate"].loc["2019-01-01":].dropna()
        xa = (inf.index.year + (inf.index.month - 0.5) / 12.0).to_numpy()
        xb = (pr.index.year + (pr.index.month - 0.5) / 12.0).to_numpy()
        lw = est["linewidth"] * escala
        ax1.plot(xa, inf.to_numpy(), **{**est, "linewidth": lw}, zorder=3)
        ax2.plot(xb, pr.to_numpy(), **{**est, "linewidth": lw}, zorder=3)
        curvas_a.append((xa, inf.to_numpy(), f"{cc} {inf.iloc[-1]:.1f}", col_txt))
        curvas_b.append((xb, pr.to_numpy(), f"{cc} {pr.iloc[-1]:.1f}", col_txt))
        stats.append(f"{cc}: pico={inf.max():.1f}% ({inf.idxmax():%Y-%m}), pr_max={pr.max():.2f}%")

    for ax in (ax1, ax2):
        ax.axhline(0.0, color=SPINE, lw=0.7, zorder=1)
        ax.set_xticks([2019, 2021, 2023, 2025])
        ax.set_xlim(2019.0, 2028.9)
        ax.set_xlabel("Año")
    ax1.set_ylim(-1.1, 15.2)
    ax1.set_ylabel("% anual")
    ax1.set_title("A. Inflación general del IPC")
    ax2.set_ylim(-0.8, 16.2)
    ax2.set_ylabel("% anual")
    ax2.set_title("B. Tasa de política monetaria")
    _etiquetar_finales_float(ax1, curvas_a)
    _etiquetar_finales_float(ax2, curvas_b)

    guardar(fig, "fig_b2_inflacion_paises.pdf")
    print("  [dato] Inflación/tasas 2019-2026: " + " | ".join(stats))


# ranura: ancha  usos: Slides08mav.tex (marcos P10 y P12, Calvo vs Rotemberg)
def fig_b2_calvo_vs_rotemberg(refresh: bool = False) -> None:
    """B2-CR. Calvo (1983) frente a Rotemberg (1982): equivalencia y divergencia.

    Calibración estándar: β=0.99, ε=6 (margen ℳ=1.20). En π̄=0 ambas curvas
    de Phillips comparten exactamente λ = (1−θ)(1−βθ)/θ = (ε−1)/ϑ.
    Con inflación tendencial positiva π̄>0, Calvo genera dispersión de precios
    relativos Δ(π̄)>1 y una pérdida real creciente 1−1/Δ respecto a (ϑ/2)(Π−1)².
    """
    beta, eps, theta0 = 0.99, 6.0, 0.75
    halo = _halo(FONDO)

    thetas = np.linspace(0.40, 0.88, 120)
    lam_grid = (1.0 - thetas) * (1.0 - beta * thetas) / thetas
    lam0 = (1.0 - theta0) * (1.0 - beta * theta0) / theta0
    vartheta0 = (eps - 1.0) / lam0

    pis_ann = np.linspace(0.0, 12.0, 121)
    Pi = (1.0 + pis_ann / 100.0) ** 0.25
    pstar = ((1.0 - theta0 * Pi ** (eps - 1.0)) / (1.0 - theta0)) ** (1.0 / (1.0 - eps))
    Delta = (1.0 - theta0) * (pstar ** (-eps)) / (1.0 - theta0 * Pi ** eps)
    loss_calvo = 100.0 * (1.0 - 1.0 / Delta)
    loss_rot = 100.0 * 0.5 * vartheta0 * (Pi - 1.0) ** 2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    escala = plt.rcParams["lines.linewidth"] / 2.0
    ax1.plot(thetas, lam_grid, **{**S1, "linewidth": S1["linewidth"] * escala}, zorder=3)
    ax1.plot([theta0], [lam0], marker="o", ms=3.8, color=TINTA, ls="none", zorder=5)
    for th, off in ((0.50, (14, 4)), (0.75, (-14, 24)), (0.85, (2, 20))):
        lm = (1.0 - th) * (1.0 - beta * th) / th
        vt = (eps - 1.0) / lm
        ax1.plot([th], [lm], marker="o", ms=2.6, color=TINTA, ls="none", zorder=4)
        t = ax1.annotate(
            f"θ={th:.2f}\nϑ={vt:.0f}", xy=(th, lm), xytext=off,
            textcoords="offset points", ha="left" if off[0] > 0 else "right",
            va="bottom" if off[1] > 5 else "center", color=TEXTO, arrowprops=FLECHA, zorder=6,
        )
        t.set_path_effects(halo)
    ax1.annotate("β=0.99, ε=6 (ℳ=1.20)", xy=(0.97, 0.96), xycoords="axes fraction",
                 ha="right", va="top", color=NOTA)
    ax1.set_xlim(0.38, 0.97)
    ax1.set_ylim(0.0, 0.85)
    ax1.set_xlabel("Prob. Calvo de no ajustar θ")
    ax1.set_ylabel("Pendiente NKPC λ")
    ax1.set_title("A. Equivalencia a 1er orden (π̄ = 0)")

    ax2.plot(pis_ann, loss_calvo, **{**S1, "linewidth": S1["linewidth"] * escala}, zorder=4)
    ax2.plot(pis_ann, loss_rot, **{**S2, "linewidth": S2["linewidth"] * escala}, zorder=3)
    ax2.annotate(f"Calvo: dispersión Δ={Delta[-1]:.2f}", xy=(9.0, float(loss_calvo[90])),
                 xytext=(5.2, 5.4), ha="center", va="bottom", color=TINTA,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Rotemberg (Δ = 1)", xy=(9.5, float(loss_rot[95])),
                 xytext=(8.6, 0.65), ha="center", va="top", color=NOTA,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("θ=0.75 ↔ ϑ=58.3", xy=(0.04, 0.96), xycoords="axes fraction",
                 ha="left", va="top", color=NOTA)
    ax2.set_xlim(0.0, 12.2)
    ax2.set_ylim(-0.2, 8.4)
    ax2.set_xlabel("Inflación tendencial π̄ (% anual)")
    ax2.set_ylabel("Pérdida de producto (% PIB)")
    ax2.set_title("B. Ruptura con inflación positiva")

    guardar(fig, "fig_b2_calvo_vs_rotemberg.pdf")
    print(f"  [dato] Calvo vs Rotemberg (β={beta}, ε={eps}, θ={theta0} -> λ={lam0:.4f}, ϑ={vartheta0:.2f}): "
          f"π̄=2%: Calvo {loss_calvo[20]:.3f}% vs Rot {loss_rot[20]:.3f}%; "
          f"π̄=6%: {loss_calvo[60]:.3f}% vs {loss_rot[60]:.3f}%; "
          f"π̄=12%: {loss_calvo[-1]:.3f}% (Δ={Delta[-1]:.4f}) vs {loss_rot[-1]:.3f}%")


# ranura: ancha  usos: Slides08mav.tex (B2 Acto I: estimación empírica Gollin + Solow-Hall)
def fig_b2_estimacion_margenes(refresh: bool = False) -> None:
    """B2-EM. Estimación empírica de márgenes: corrección de Gollin y regresión de Hall.

    Lee ``data_curso/b2_margenes_estimados.json`` (generado por ``scripts/margenes_nk_b2.py``).
    Panel A: margen implícito ℳ̂=(1−α)/s_L bajo α=1/3 con s_L cruda vs ajuste Gollin.
    Panel B: MCO (sesgo procíclico/utilización) frente a Hall IV (instrumento defensa).
    """
    import json

    ruta = DATA / "b2_margenes_estimados.json"
    d = json.loads(ruta.read_text(encoding="utf-8"))
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: Gollin en 4 países
    gp = d["gollin_paises"]
    paises = [r["pais"] for r in gp]
    m_crudo = [r["M_crudo"] for r in gp]
    m_gollin = [r["M_gollin"] for r in gp]
    x = np.arange(len(paises))
    w = 0.34
    ax1.axhline(1.0, color=SPINE, lw=0.8, ls="--", zorder=1)
    ax1.bar(x - w / 2, m_crudo, w, color=BARRA_COLORES[0], edgecolor=TINTA, lw=0.6, zorder=3)
    ax1.bar(x + w / 2, m_gollin, w, color=BARRA_COLORES[2], hatch=BARRA_HATCH[1],
            edgecolor=TINTA, lw=0.6, zorder=3)
    for k in range(len(paises)):
        ax1.text(x[k] - w / 2, m_crudo[k] + 0.05, f"{m_crudo[k]:.2f}",
                 ha="center", va="bottom", fontsize=6.2, color=TINTA, zorder=5)
        ax1.text(x[k] + w / 2, m_gollin[k] + 0.05, f"{m_gollin[k]:.2f}",
                 ha="center", va="bottom", fontsize=6.2, color=TEXTO, zorder=5)
    ax1.annotate("Sólida: sₗ cruda\nRayada: ajuste Gollin", xy=(0.03, 0.97),
                 xycoords="axes fraction", ha="left", va="top", color=TEXTO).set_path_effects(halo)
    ax1.annotate(f"MEX: {gp[-1]['self_emp_pct']:.0f}% autoemp.",
                 xy=(3 + w / 2, m_gollin[-1]), xytext=(1.58, 1.88),
                 ha="center", va="bottom", fontsize=6.2, color=NOTA,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.set_xticks(x, paises)
    ax1.set_ylim(0.0, 2.95)
    ax1.set_ylabel("Margen implícito ℳ̂ (α=1/3)")
    ax1.set_title("A. Sesgo de autoempleo (Gollin)")
    ax1.grid(axis="x", visible=False)

    # Panel B: Solow-Hall en EE.UU.
    ests = d["hall_eeuu"]["estimaciones"]
    etqs = ["MCO\nsin util.", "MCO\n+ util.", "Hall IV\n(defensa)", "Hall IV\n+ util."]
    ypos = np.arange(len(ests))[::-1]
    ax2.axvline(1.0, color=SPINE, lw=0.8, ls="--", zorder=1)
    for idx, row in enumerate(ests):
        y = ypos[idx]
        mu, ee = float(row["M"]), float(row["ee"])
        es_iv = row["F"] is not None
        col = TINTA if es_iv else NOTA
        ax2.plot([mu - ee, mu + ee], [y, y], color=col, lw=1.6, ls="-", zorder=3)
        ax2.plot([mu - ee, mu - ee], [y - 0.11, y + 0.11], color=col, lw=0.9, zorder=3)
        ax2.plot([mu + ee, mu + ee], [y - 0.11, y + 0.11], color=col, lw=0.9, zorder=3)
        if es_iv:
            ax2.scatter([mu], [y], s=32, marker="D", color=TINTA, zorder=5)
        else:
            ax2.scatter([mu], [y], s=28, facecolor=FONDO, edgecolor=TINTA, linewidth=1.0, zorder=5)
        ax2.text(mu, y + 0.18, f"{mu:.2f} ({ee:.2f})", ha="center", va="bottom",
                 fontsize=6.2, color=col, zorder=6)
    ax2.annotate("IV defensa:\nF = 1.62–1.75", xy=(0.97, 0.96), xycoords="axes fraction",
                 ha="right", va="top", fontsize=6.3, color=NOTA).set_path_effects(halo)
    ax2.set_yticks(ypos, etqs, fontsize=6.5)
    ax2.set_xlim(0.35, 2.85)
    ax2.set_ylim(-0.6, 3.65)
    ax2.set_xlabel("Margen estimado ℳ̂ (±1 e.e.)")
    ax2.set_title("B. Solow–Hall en EE.UU.")
    ax2.grid(axis="y", visible=False)

    guardar(fig, "fig_b2_estimacion_margenes.pdf")


# ranura: ancha  usos: Slides08mav.tex (B2 Acto I: IRFs modelo NK de 3 ecuaciones)
def fig_b2_nk_3eq_irfs(refresh: bool = False) -> None:
    """B2-NK. Respuestas de impulso en el modelo neokeynesiano de tres ecuaciones.

    Lee ``data_curso/b2_nk_hank_irfs.json`` (solución Klein de ``modelos/new_keynesian_3eq.mod``).
    Muestra y_gap (x̃), inflación anualizada (π̂) y tasa nominal (î) ante choques
    de política (+25 pb trimestrales), demanda (+rⁿ) y costos (+u).
    """
    import json
    from matplotlib.ticker import MaxNLocator

    d = json.loads((DATA / "b2_nk_hank_irfs.json").read_text(encoding="utf-8"))["nk_3eq"]
    t = np.arange(13)
    halo = _halo(FONDO)

    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], layout="constrained")
    specs = [
        (axes[0], "monetario", "A. Choque monetario", (-0.78, 0.90),
         {"i": (1.0, 3.6, 0.45), "y": (2.0, 4.5, -0.05), "pi": (1.0, 4.0, -0.58)}),
        (axes[1], "demanda", "B. Demanda (+rⁿ)", (-0.25, 0.90),
         {"y": (0.0, 2.8, 0.68), "pi": (0.0, 5.2, 0.44), "i": (1.0, 5.5, 0.12)}),
        (axes[2], "oferta", "C. Costos (+u)", (-0.98, 2.85),
         {"pi": (0.0, 3.6, 2.15), "i": (1.0, 5.0, 1.15), "y": (2.0, 5.0, -0.74)}),
    ]
    for ax, clave, titulo, ylim, pos in specs:
        y = np.array(d[clave]["y_gap"][:13])
        pi = np.array(d[clave]["pi_anual"][:13])
        ii = np.array(d[clave]["i_anual"][:13])
        ax.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
        ax.plot(t, ii, **S1, zorder=4)
        ax.plot(t, pi, **S2, zorder=3)
        ax.plot(t, y, **S3, zorder=3)

        it, ix_t, iy_t = int(pos["i"][0]), pos["i"][1], pos["i"][2]
        yt, yx_t, yy_t = int(pos["y"][0]), pos["y"][1], pos["y"][2]
        pt, px_t, py_t = int(pos["pi"][0]), pos["pi"][1], pos["pi"][2]
        ax.annotate("î", xy=(it, ii[it]), xytext=(ix_t, iy_t), ha="left", va="center",
                    color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
        ax.annotate("π̂", xy=(pt, pi[pt]), xytext=(px_t, py_t), ha="left", va="center",
                    color=TEXTO, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
        ax.annotate("x̃", xy=(yt, y[yt]), xytext=(yx_t, yy_t), ha="left", va="center",
                    color=NOTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
        ax.set_xlim(-0.3, 12.4)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Trimestres")
        ax.set_title(titulo)
    axes[0].set_ylabel("pp anual / % brecha")

    guardar(fig, "fig_b2_nk_3eq_irfs.pdf")


# ranura: ancha  usos: Slides08mav.tex (B2 Acto I: puente discreto RANK vs HANK)
def fig_b2_rank_vs_hank(refresh: bool = False) -> None:
    """B2-RH. Política monetaria (−25 pb) en RANK frente a HANK de 1 y 2 activos.

    Lee ``data_curso/b2_nk_hank_irfs.json`` (generado por ``scripts/hank_puente_b2.py``).
    Panel A: respuesta del consumo agregado en RANK, HANK-1A y HANK-2A (W-HtM).
    Panel B: descomposición de Auclert (efecto de las tasas y efecto del ingreso inducido por Y) en HANK-2A.
    """
    import json
    from matplotlib.ticker import MaxNLocator

    d = json.loads((DATA / "b2_nk_hank_irfs.json").read_text(encoding="utf-8"))
    t = np.arange(17)
    rank_c = np.array(d["rank"]["dC_pct"][:17])
    h1_c = np.array(d["hank_1_activo"]["dC_pct"][:17])
    h2_c = np.array(d["hank_2_activos"]["dC_pct"][:17])
    h2_dir = np.array(d["hank_2_activos"]["directo_pct"][:17])
    h2_ind = np.array(d["hank_2_activos"]["indirecto_pct"][:17])
    share_ind = 100.0 * float(d["hank_2_activos"]["cuota_indirecta_acum"])
    w_htm = 100.0 * float(d["hank_2_activos"]["wealthy_htm_share"])
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    ax1.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax1.plot(t, rank_c, **S2, zorder=3)
    ax1.plot(t, h1_c, **S3, zorder=3)
    ax1.plot(t, h2_c, **S1, zorder=4)
    ax1.annotate(f"RANK ({rank_c[0]:+.2f}%)", xy=(0.5, rank_c[0] * 0.85), xytext=(5.0, 0.42),
                 ha="left", va="center", color=TEXTO, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate(f"HANK-1A ({h1_c[0]:+.2f}%)", xy=(2.0, h1_c[2]), xytext=(5.5, 0.28),
                 ha="left", va="center", color=NOTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate(f"HANK-2A ({h2_c[0]:+.2f}%)\n{w_htm:.0f}% W-HtM", xy=(2.0, h2_c[2]),
                 xytext=(5.2, 0.08), ha="left", va="center", color=TINTA,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.set_xlim(-0.3, 16.3)
    ax1.set_ylim(-0.02, 0.50)
    ax1.xaxis.set_major_locator(MaxNLocator(4))
    ax1.set_xlabel("Trimestres")
    ax1.set_ylabel("Consumo (% EE)")
    ax1.set_title("A. Consumo agregado (−25 pb)")

    ax2.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax2.fill_between(t, 0.0, h2_ind, color=BARRA_COLORES[2], alpha=0.45, zorder=2)
    ax2.plot(t, h2_c, **S1, zorder=4)
    ax2.plot(t, h2_dir, **S3, zorder=3)
    ax2.plot(t, h2_ind, **S2, zorder=3)
    ax2.annotate("Total ΔC", xy=(1.0, h2_c[1]), xytext=(4.8, 0.34),
                 ha="left", va="center", color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Directo (tasa r)", xy=(2.0, h2_dir[2]), xytext=(5.8, 0.20),
                 ha="left", va="center", color=NOTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate(f"Ingreso (Y)\n{share_ind:.0f}% acum.", xy=(4.0, h2_ind[4]),
                 xytext=(5.8, 0.08), ha="left", va="center", color=TEXTO,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.set_xlim(-0.3, 16.3)
    ax2.set_ylim(-0.04, 0.42)
    ax2.xaxis.set_major_locator(MaxNLocator(4))
    ax2.set_xlabel("Trimestres")
    ax2.set_ylabel("Aporte a ΔC (% EE)")
    ax2.set_title("B. Descomposición de Auclert (2A)")

    guardar(fig, "fig_b2_rank_vs_hank.pdf")


# ranura: ancha  usos: Slides08mav.tex (B2 Acto II: Merz-Andolfatto vs RBC)
def fig_b2_merz_andolfatto_irfs(refresh: bool = False) -> None:
    """B2-MA. Merz (1995) – Andolfatto (1996) frente al RBC ante un choque de PTF de +0.7%.

    Lee ``data_curso/b2_labor_dmp_enoe.json`` (generado por ``scripts/ciclos_dmp_b2.py``).
    Panel A: joroba del producto en búsqueda y amortiguación del empleo frente a horas RBC.
    Panel B: vacantes v, tensión por unidad efectiva, producto por hora y empleo al cierre.
    """
    import json
    from matplotlib.ticker import MaxNLocator

    dm = json.loads((DATA / "b2_labor_dmp_enoe.json").read_text(encoding="utf-8"))["merz_andolfatto"]
    ma, rbc = dm["MA"], dm["RBC"]
    t = np.arange(17)
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    ax1.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax1.plot(t, ma["y"][:17], **S1, zorder=4)
    ax1.plot(t, rbc["y"][:17], **S2, zorder=3)
    ax1.plot(t, rbc["l"][:17], **S3, zorder=3)
    ax1.plot(t, ma["n"][:17], **S4, zorder=4)
    ax1.annotate("Y MA (joroba)", xy=(1.0, ma["y"][1]), xytext=(4.8, 1.04),
                 ha="left", va="center", color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate("Y RBC", xy=(6.0, rbc["y"][6]), xytext=(4.5, 0.56),
                 ha="left", va="center", color=TEXTO, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate("Horas RBC", xy=(2.0, rbc["l"][2]), xytext=(5.5, 0.36),
                 ha="left", va="center", color=NOTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate("Empleo MA al cierre", xy=(4.0, ma["n"][4]), xytext=(6.2, 0.14),
                 ha="left", va="center", color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.set_xlim(-0.3, 16.3)
    ax1.set_ylim(-0.04, 1.15)
    ax1.xaxis.set_major_locator(MaxNLocator(4))
    ax1.set_xlabel("Trimestres")
    ax1.set_ylabel("Desviación (% EE)")
    ax1.set_title("A. Producto y trabajo (+0.7% PTF)")

    ax2.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax2.plot(t, ma["v"][:17], **S1, zorder=4)
    ax2.plot(t, ma["prod"][:17], **S2, zorder=3)
    ax2.plot(t, ma["theta"][:17], **S3, zorder=3)
    ax2.plot(t, ma["n"][:17], **S4, zorder=2)
    ax2.annotate(f"Vacantes v (+{ma['v'][0]:.2f}%)", xy=(0.3, 1.00), xytext=(3.6, 1.16),
                 ha="left", va="center", color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Producto por hora", xy=(4.0, ma["prod"][4]), xytext=(6.2, 0.80),
                 ha="left", va="center", color=TEXTO, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Tensión θ", xy=(6.0, ma["theta"][6]), xytext=(6.8, 0.42),
                 ha="left", va="center", color=NOTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Empleo al cierre", xy=(5.0, ma["n"][5]), xytext=(7.2, 0.17),
                 ha="left", va="center", color=TEXTO, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.set_xlim(-0.3, 16.3)
    ax2.set_ylim(-0.04, 1.42)
    ax2.xaxis.set_major_locator(MaxNLocator(4))
    ax2.set_xlabel("Trimestres")
    ax2.set_title("B. Contratación y productividad")

    guardar(fig, "fig_b2_merz_andolfatto_irfs.pdf")


# ranura: ancha  usos: Slides08mav.tex (B2 Acto II: matriz ENOE 4x4 y volatilidad)
def fig_b2_enoe_flujos(refresh: bool = False) -> None:
    """B2-EN. Flujos laborales 4×4 en México (ENOE) y márgenes de ajuste cíclico.

    Lee ``data_curso/b2_labor_dmp_enoe.json`` (calculado sobre los 231 meses de la ENOE).
    Panel A: matriz de transición Markov mensual entre Formal, Informal, Desempleo e Inactivo.
    Panel B: volatilidad cíclica del desempleo frente a informalidad e inactividad.
    """
    import json

    de = json.loads((DATA / "b2_labor_dmp_enoe.json").read_text(encoding="utf-8"))["enoe_mexico"]
    P = de["P_media"]
    vols = de["volatilidad_ciclo_pp"]
    nivs = de["niveles_medios_pct"]
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    orig = [("F", "Formal"), ("I", "Informal"), ("U", "Desemp."), ("N", "Inactivo")]
    dest = ["F", "I", "U", "N"]
    ypos = np.arange(len(orig))[::-1]
    left = np.zeros(len(orig))
    for k, d_col in enumerate(dest):
        vals = np.array([100.0 * float(P[f"p_{o_row}{d_col}"]) for o_row, _ in orig])
        ax1.barh(ypos, vals, left=left, height=0.56, color=BARRA_COLORES[k],
                 hatch=BARRA_HATCH[k], edgecolor=TINTA, lw=0.6, zorder=3)
        for idx, v in enumerate(vals):
            if v >= 11.5:
                ax1.text(left[idx] + v / 2.0, ypos[idx], f"{v:.0f}%",
                         ha="center", va="center", fontsize=6.2,
                         color=FONDO if k == 0 else TINTA, zorder=5)
        left += vals
    ax1.set_yticks(ypos, [lbl for _, lbl in orig], fontsize=6.5)
    ax1.set_xlim(0.0, 100.0)
    ax1.set_xlabel("Destino mensual (%)")
    ax1.set_title("A. Matriz ENOE (F | I | U | N)")
    ax1.grid(axis="y", visible=False)

    cats = ["EUA u", "MEX u", "MEX inf", "MEX inac"]
    vals_v = [float(vols["EUA_u"]), float(vols["MEX_u"]),
              float(vols["MEX_inf"]), float(vols["MEX_inac"])]
    cols_v = [BARRA_COLORES[0], BARRA_COLORES[1], BARRA_COLORES[2], BARRA_COLORES[3]]
    hats_v = [BARRA_HATCH[0], BARRA_HATCH[0], BARRA_HATCH[1], BARRA_HATCH[2]]
    xv = np.arange(len(cats))
    for idx, (vv, cc, hh) in enumerate(zip(vals_v, cols_v, hats_v)):
        ax2.bar([xv[idx]], [vv], 0.56, color=cc, hatch=hh, edgecolor=TINTA, lw=0.6, zorder=3)
        ax2.text(xv[idx], vv + 0.04, f"{vv:.2f}", ha="center", va="bottom",
                 fontsize=6.4, color=TINTA, zorder=5)
    ax2.annotate(f"u MEX: {nivs['u_mx']:.1f}%\nInf./emp.: {nivs['inf_sobre_emp']:.1f}%",
                 xy=(0.96, 0.96), xycoords="axes fraction", ha="right", va="top",
                 fontsize=6.3, color=TEXTO).set_path_effects(halo)
    ax2.set_xticks(xv, cats, fontsize=6.3)
    ax2.set_ylim(0.0, 1.54)
    ax2.set_ylabel("Desv. estándar cíclica (pp)")
    ax2.set_title("B. Volatilidad cíclica (pp)")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_b2_enoe_flujos.pdf")


# ranura: ancha  usos: Slides08mav.tex (B2 Acto II: equilibrio Beveridge y comparativa EUA/Europa)
def fig_b2_beveridge_equilibrio(refresh: bool = False) -> None:
    """B2-BE. Lugar geométrico (u,v) en DMP y curvas de Beveridge comparadas.

    Lee ``data_curso/b2_labor_dmp_enoe.json`` (generado por ``scripts/ciclos_dmp_b2.py``).
    Panel A: intersección teórica entre curva de Beveridge y rayos de libre entrada v=θ*u.
    Panel B: trayectorias observadas de USA, DEU y FRA (beveridge_uv.csv) pre vs post 2020.
    """
    import json

    be = json.loads((DATA / "b2_labor_dmp_enoe.json").read_text(encoding="utf-8"))["beveridge_equilibrio"]
    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: equilibrio DMP teórico en (u, v)
    ug = np.array(be["u_grid_pct"])
    v_100 = np.array(be["v_curva_Am100_pct"])
    v_080 = np.array(be["v_curva_Am080_pct"])
    eq = be["equilibrios"]

    ax1.plot(ug, v_100, **S1, zorder=4)
    ax1.plot(ug, v_080, **S2, zorder=3)
    u_ray = np.linspace(0.0, 6.6, 50)
    for key, ls, col in [("base", ":", NOTA), ("recesion_A", "--", SPINE), ("eficiencia_Am", "-.", SPINE)]:
        th = float(eq[key]["theta"])
        ax1.plot(u_ray, th * u_ray, color=col, lw=0.85, ls=ls, zorder=1)

    pts = [
        ("base", "o", TINTA, (-8, -12, "right", "top"), r"$E_0$"),
        ("recesion_A", "s", FONDO, (6, -10, "left", "top"), r"$E_A$ (↓A)"),
        ("eficiencia_Am", "D", TINTA, (6, 8, "left", "bottom"), r"$E'$ (↓$A_m$)"),
    ]
    for key, mk, fcol, (dx, dy, ha, va), lbl in pts:
        ux, vx = eq[key]["u_pct"], eq[key]["v_pct"]
        ax1.scatter([ux], [vx], s=32, marker=mk, facecolor=fcol, edgecolor=TINTA, linewidth=1.0, zorder=5)
        ax1.annotate(lbl, xy=(ux, vx), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va=va, fontsize=6.4, color=TINTA, zorder=6).set_path_effects(halo)

    ax1.annotate("", xy=(eq["recesion_A"]["u_pct"], eq["recesion_A"]["v_pct"]),
                 xytext=(eq["base"]["u_pct"], eq["base"]["v_pct"]),
                 arrowprops={**FLECHA, "color": TINTA, "lw": 1.0, "shrinkA": 4, "shrinkB": 4}, zorder=5)
    ax1.annotate("", xy=(eq["eficiencia_Am"]["u_pct"], eq["eficiencia_Am"]["v_pct"]),
                 xytext=(eq["base"]["u_pct"], eq["base"]["v_pct"]),
                 arrowprops={**FLECHA, "color": TINTA, "lw": 1.0, "shrinkA": 4, "shrinkB": 4}, zorder=5)
    ax1.annotate("BC ($A_m$=1.0)", xy=(5.6, 1.8), xytext=(5.5, 1.35), ha="center", va="top",
                 fontsize=6.3, color=TINTA).set_path_effects(halo)
    ax1.annotate("BC' ($A_m$=0.8)", xy=(5.5, 3.0), xytext=(5.4, 3.65), ha="center", va="bottom",
                 fontsize=6.3, color=TEXTO).set_path_effects(halo)
    ax1.set_xlim(1.8, 6.8)
    ax1.set_ylim(0.6, 5.8)
    ax1.set_xlabel("Tasa de desempleo u (%)")
    ax1.set_ylabel("Tasa de vacantes v (%)")
    ax1.set_title("A. Equilibrio (u, v) en DMP")

    # Panel B: internacional (USA, DEU, FRA) pre vs post 2020
    puv = be["paises_uv"]
    specs_p = [
        ("USA", S1, TINTA, (8.6, 6.8), "USA"),
        ("DEU", S2, TEXTO, (3.1, 5.5), "DEU"),
        ("FRA", S3, NOTA, (9.8, 3.3), "FRA"),
    ]
    for cc, st_post, col, txt_pos, lbl in specs_p:
        pu, pv = puv[cc]["pre_u"][-20:], puv[cc]["pre_v"][-20:]
        qu, qv = puv[cc]["post_u"], puv[cc]["post_v"]
        ax2.plot(pu, pv, color=NOTA, lw=0.85, ls=":", zorder=2)
        ax2.plot(qu, qv, **{**st_post, "linewidth": 1.25}, zorder=4)
        ax2.scatter([qu[-1]], [qv[-1]], s=24, color=TINTA, zorder=5)
        ax2.annotate(lbl, xy=(qu[len(qu) // 3], qv[len(qv) // 3]), xytext=txt_pos,
                     ha="center", va="center", fontsize=6.5, color=col,
                     arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Punteada: 2015–19\nTrazo: 2020–26", xy=(0.97, 0.96), xycoords="axes fraction",
                 ha="right", va="top", fontsize=6.2, color=NOTA).set_path_effects(halo)
    ax2.set_xlim(2.4, 13.6)
    ax2.set_ylim(0.9, 7.9)
    ax2.set_xlabel("Tasa de desempleo u (%)")
    ax2.set_ylabel("Tasa de vacantes v (%)")
    ax2.set_title("B. EUA vs. Europa (2015–2026)")

    guardar(fig, "fig_b2_beveridge_equilibrio.pdf")


# ranura: ancha  usos: Slides08mav.tex (B2 Acto II: mecanismos frente al enigma de Shimer)
def fig_b2_shimer_mecanismos(refresh: bool = False) -> None:
    """B2-SM. Respuesta de tensión laboral θ(A) y rol del excedente fundamental A−b.

    Lee ``data_curso/b2_labor_dmp_enoe.json`` (generado por ``scripts/ciclos_dmp_b2.py``).
    Panel A: sensibilidad θ(A) bajo Shimer, Nash (b=0.71), Hall-Milgrom, HM y salario rígido.
    Panel B: elasticidad ε(θ,A) en función de b bajo Nash frente a Hall-Milgrom y límite CRK.
    """
    import json

    dc = json.loads((DATA / "b2_labor_dmp_enoe.json").read_text(encoding="utf-8"))["dmp_comparativa"]
    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: theta(A) en A - 1 (%)
    da = 100.0 * (np.array(dc["a_grid"]) - 1.0)
    sh = np.array(dc["shimer"]["theta_grid"])
    n71 = np.array(dc["nash_b71"]["theta_grid"])
    hm_cr = np.array(dc["hall_milgrom"]["theta_grid"])
    hm_alt = np.array(dc["hagedorn_manovskii"]["theta_grid"])
    hr = np.array(dc["hall_rigido"]["theta_grid"])

    ax1.axhline(1.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax1.axvline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax1.plot(da, hr, color=TEXTO, lw=1.2, ls=(0, (3, 1.5, 1, 1.5)), zorder=3)
    ax1.plot(da, hm_alt, **S1, zorder=4)
    ax1.plot(da, hm_cr, **S2, zorder=4)
    ax1.plot(da, n71, color=NOTA, lw=1.0, ls="--", zorder=2)
    ax1.plot(da, sh, **S3, zorder=2)

    ax1.annotate(f"Hall rígido (ε={dc['hall_rigido']['elasticidad_theta_A']:.0f})",
                 xy=(da[-4], hr[-4]), xytext=(-1.2, 2.75), ha="right", va="center",
                 fontsize=6.2, color=TEXTO, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate(f"HM (ε={dc['hagedorn_manovskii']['elasticidad_theta_A']:.1f})",
                 xy=(da[-1], hm_alt[-1]), xytext=(-0.4, 2.28), ha="right", va="center",
                 fontsize=6.2, color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate(f"Hall–Milgrom (ε={dc['hall_milgrom']['elasticidad_theta_A']:.1f})",
                 xy=(da[-1], hm_cr[-1]), xytext=(-0.2, 1.78), ha="right", va="center",
                 fontsize=6.2, color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate(f"Nash b=0.71 ({dc['nash_b71']['elasticidad_theta_A']:.1f})",
                 xy=(da[-1], n71[-1]), xytext=(1.5, 0.72), ha="center", va="top",
                 fontsize=6.1, color=NOTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate(f"Shimer base ({dc['shimer']['elasticidad_theta_A']:.1f})",
                 xy=(da[-2], sh[-2]), xytext=(2.4, 0.34), ha="center", va="top",
                 fontsize=6.1, color=NOTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.set_xlim(-4.1, 4.2)
    ax1.set_ylim(0.1, 3.05)
    ax1.set_xlabel("Choque de productividad ΔA (% EE)")
    ax1.set_ylabel("Tensión relativa θ / θ₀")
    ax1.set_title("A. Respuesta θ(A) por mecanismo")

    # Panel B: elasticidad en función de b y cota teórica de Shimer 1 / [φ (1 - b)]
    ce = dc["curva_excedente"]
    bg = np.array(ce["b_grid"])
    eg50 = np.array(ce["elast_gamma_050"])
    cota_ls = np.minimum(2.0 / (1.0 - bg), 28.0)

    ax2.axvspan(0.40, 0.74, color=BARRA_COLORES[2], alpha=0.35, zorder=1)
    ax2.plot(bg, cota_ls, **S2, zorder=2)
    ax2.plot(bg, eg50, **S1, zorder=3)

    b_hm, e_hm = dc["hall_milgrom"]["b"], dc["hall_milgrom"]["elasticidad_theta_A"]
    e_n71 = dc["nash_b71"]["elasticidad_theta_A"]
    ax2.scatter([0.955], [dc["hagedorn_manovskii"]["elasticidad_theta_A"]], s=34, color=TINTA, zorder=5)
    ax2.scatter([b_hm], [e_hm], s=36, marker="D", color=TINTA, zorder=5)
    ax2.scatter([b_hm], [e_n71], s=26, facecolor=FONDO, edgecolor=TINTA, linewidth=1.0, zorder=5)
    ax2.annotate("", xy=(b_hm, e_hm - 0.6), xytext=(b_hm, e_n71 + 0.6),
                 arrowprops={**FLECHA, "color": TINTA, "lw": 1.1}, zorder=5)

    ax2.annotate(f"Hall–Milgrom\nb=0.71, ε={e_hm:.1f}", xy=(b_hm, e_hm), xytext=(0.43, 16.5),
                 ha="left", va="center", fontsize=6.2, color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Cota 1/[φ(1−b)]", xy=(0.81, 10.5), xytext=(0.64, 10.8),
                 ha="right", va="center", fontsize=6.1, color=TEXTO, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Nash flexible", xy=(0.85, 7.1), xytext=(0.74, 1.5),
                 ha="left", va="center", fontsize=6.1, color=TINTA, arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("HM (b=0.96)", xy=(0.955, dc["hagedorn_manovskii"]["elasticidad_theta_A"]),
                 xytext=(0.79, 23.8), ha="center", va="center", fontsize=6.2, color=TINTA,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax2.annotate("Costo procíclico\n(rango empírico)", xy=(0.42, 24.5), xytext=(0.42, 24.5),
                 ha="left", va="top", fontsize=6.0, color=NOTA).set_path_effects(halo)
    ax2.set_xlim(0.38, 0.98)
    ax2.set_ylim(0.0, 26.5)
    ax2.set_xlabel("Valor de no empleo b (A = 1)")
    ax2.set_ylabel("Elasticidad ε(θ, A)")
    ax2.set_title("B. Excedente fundamental A − b")

    guardar(fig, "fig_b2_shimer_mecanismos.pdf")


# ranura: ancha  usos: Slides07mav.tex (EUA vs Cho-Cooley y Labor hoarding)
def fig_b1_labor_institutions(refresh: bool = False) -> None:
    """Compara volatilidad relativa de empleo, jornada y productividad en EUA y modelos."""
    from scripts.momentos_trabajo_b1 import momentos_datos, momentos_modelos

    us = momentos_datos().set_index("filtro").loc["HP(1600)"]
    mods = momentos_modelos(hp=1600).set_index("modelo")
    cc = mods.loc["Cho-Cooley base (.5,2,0)"]
    lh = mods.loc["Labor hoarding + semana cap. (.33)"]
    rbc = mods.loc["RBC divisible (nu=1.5)"]
    hr = mods.loc["Hansen-Rogerson (nu=0)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    halo = _halo(FONDO)

    # Panel A: volatilidad relativa por margen (EUA vs Cho-Cooley vs Labor Hoarding)
    cats = ["Empleo\nσ(E)/σ(y)", "Jornada\nσ(h)/σ(y)", "Horas\nσ(H)/σ(y)"]
    x = np.arange(len(cats))
    w = 0.25
    vals = [
        ("EUA datos", [float(us.E_y), float(us.h_y), float(us.H_y)], BARRA_COLORES[0], BARRA_HATCH[0]),
        ("Cho–Cooley", [float(cc.E_y), float(cc.h_y), float(cc.H_y)], BARRA_COLORES[1], BARRA_HATCH[1]),
        ("Labor hoarding", [float(lh.E_y), float(lh.h_y), float(lh.H_y)], BARRA_COLORES[2], BARRA_HATCH[2]),
    ]
    for k, (lab, v, col, hat) in enumerate(vals):
        bars = ax1.bar(x + (k - 1) * w, v, w, color=col, hatch=hat, edgecolor=TINTA, lw=0.6, zorder=3)
        for bx, by in zip(x + (k - 1) * w, v):
            ax1.text(bx, by + 0.03, f"{by:.2f}", ha="center", va="bottom",
                     fontsize=6.5, color=TINTA if k == 0 else TEXTO, zorder=5)
    ax1.annotate("Sólido: EUA\nRayado: Cho–Cooley\nPunteado: Hoarding + κ",
                 xy=(0.03, 0.97), xycoords="axes fraction", ha="left", va="top",
                 color=TEXTO).set_path_effects(halo)
    ax1.set_xticks(x, cats)
    ax1.set_ylim(0, 1.56)
    ax1.set_ylabel("Desviación relativa a σ(y)")
    ax1.set_title("A. Dos márgenes vs. EUA")
    ax1.grid(axis="x", visible=False)

    # Panel B: trade-off sigma(Y) vs corr(H, Y/H)
    puntos = [
        ("EUA", float(us.sd_y), float(us.corr_H_prod), True, (-6, 5, "right", "bottom")),
        ("RBC div.", float(rbc.sd_y), float(rbc.corr_H_prod), False, (-4, -8, "left", "top")),
        ("Hansen–R.", float(hr.sd_y), float(hr.corr_H_prod), False, (-6, -7, "right", "top")),
        ("Cho–Cooley", float(cc.sd_y), float(cc.corr_H_prod), False, (4, 6, "left", "bottom")),
        ("Hoarding + κ", float(lh.sd_y), float(lh.corr_H_prod), False, (-6, 5, "right", "bottom")),
    ]
    ax2.axhline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax2.axvline(float(us.sd_y), color=SPINE, lw=0.8, ls="--", zorder=1)
    for lab, px, py, is_data, (dx, dy, ha, va) in puntos:
        if is_data:
            ax2.scatter([px], [py], s=42, marker="D", color=TINTA, zorder=5)
        else:
            ax2.scatter([px], [py], s=30, facecolor=FONDO, edgecolor=TINTA, linewidth=1.1, zorder=4)
        ax2.annotate(lab, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va=va, color=TINTA if is_data else TEXTO, zorder=6).set_path_effects(halo)
    ax2.set_xlim(1.12, 2.08)
    ax2.set_ylim(-0.28, 1.24)
    ax2.set_xlabel("Volatilidad del PIB σ(y), %")
    ax2.set_ylabel("corr(H, Y/H)")
    ax2.set_title("B. Ciclo vs. productividad")
    guardar(fig, "fig_b1_labor_institutions.pdf")


# ranura: ancha  usos: Slides04mav.tex (Apéndice producción doméstica CES)
def fig_a4_produccion_domestica_ces(refresh: bool = False) -> None:
    """A4-H. Producción doméstica CES: reasignación de horas, volatilidad y FEVD.

    Usa a4_home_prod_ces.mod comparando calibración base (ς_c=0.60, ς_h=0.05)
    frente a alta sustituibilidad (ς_c=0.75, ς_h=-0.20).
    """
    from matplotlib.ticker import MaxNLocator
    from puremacro.dsge import load_mod

    mod_path = BASE / "modelos/a4_home_prod_ces.mod"
    m_base = load_mod(mod_path)
    m_high = load_mod(mod_path, params={
        "chi": 0.5100, "eta": 0.4390, "varsigma_c": 0.75, "varsigma_h": -0.20,
    })

    H = 16
    irf_b = m_base.irf("e_m", H, size=0.01)
    irf_h = m_high.irf("e_m", H, size=0.01)
    cm_b = 100.0 * irf_b["cm"].to_numpy() / float(m_base.steady_state["cm"])
    cm_h = 100.0 * irf_h["cm"].to_numpy() / float(m_high.steady_state["cm"])
    m_b = 100.0 * irf_b["m"].to_numpy() / float(m_base.steady_state["m"])
    m_h = 100.0 * irf_h["m"].to_numpy() / float(m_high.steady_state["m"])
    t = np.arange(len(cm_b))

    def _stats(m):
        cov = m.theoretical_moments(hp_filter=1600).covariance
        ss = m.steady_state
        sy = np.sqrt(float(cov.loc["ym", "ym"])) / float(ss["ym"])
        sc = np.sqrt(float(cov.loc["cm", "cm"])) / float(ss["cm"])
        sl = np.sqrt(float(cov.loc["l_m", "l_m"])) / float(ss["l_m"])
        fv = m.fevd(horizons=(1,))
        fe_c = float(fv.loc[("cm", 1), "e_h"])
        fe_l = float(fv.loc[("l_m", 1), "e_h"])
        return 100.0 * sc / sy, 100.0 * sl / sy, fe_c, fe_l

    vb = _stats(m_base)
    vh = _stats(m_high)

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"],
                                   layout="constrained")

    ax1.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax1.plot(t, cm_h, color=TINTA, lw=1.7, ls="-", zorder=4)
    ax1.plot(t, cm_b, color=NOTA, lw=1.2, ls="--", zorder=3)
    ax1.plot(t, m_b, color=NOTA, lw=1.2, ls="--", zorder=3)
    ax1.plot(t, m_h, color=TINTA, lw=1.7, ls="-", zorder=4)

    ax1.annotate("cₘ alta sust.", xy=(4.0, cm_h[3]), xytext=(6.2, 1.98),
                 ha="left", va="bottom", color=TINTA, arrowprops=FLECHA,
                 zorder=6).set_path_effects(halo)
    ax1.annotate("cₘ base", xy=(5.0, cm_b[4]), xytext=(6.8, 0.48),
                 ha="left", va="top", color=NOTA, arrowprops=FLECHA,
                 zorder=6).set_path_effects(halo)
    ax1.annotate("horas hogar m (base)", xy=(5.0, m_b[4]),
                 xytext=(5.2, -0.34), ha="left", va="bottom", color=NOTA,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate("m alta sust.", xy=(4.0, m_h[3]), xytext=(6.2, -1.68),
                 ha="left", va="top", color=TINTA, arrowprops=FLECHA,
                 zorder=6).set_path_effects(halo)
    ax1.set_xlim(-0.4, H + 0.4)
    ax1.set_ylim(-1.95, 2.35)
    ax1.xaxis.set_major_locator(MaxNLocator(5))
    ax1.set_xlabel("Trimestres")
    ax1.set_ylabel("Desviación (% EE)")
    ax1.set_title("A. Choque +1% mercado (eₘ)")

    x = np.arange(4)
    w = 0.34
    ax2.bar(x - w / 2, vb, w, color=BARRA_COLORES[1], edgecolor=TINTA, lw=0.6, zorder=3)
    ax2.bar(x + w / 2, vh, w, color=BARRA_COLORES[3], hatch=BARRA_HATCH[1],
            edgecolor=TINTA, lw=0.6, zorder=3)
    for k in range(4):
        ax2.text(x[k] - w / 2, vb[k] + 1.4, f"{vb[k]:.0f}", ha="center",
                 va="bottom", color=NOTA, zorder=5)
        ax2.text(x[k] + w / 2, vh[k] + 1.4, f"{vh[k]:.0f}", ha="center",
                 va="bottom", color=TINTA, zorder=5)
    ax2.axvline(1.5, color=SPINE, lw=0.75, ls="--", zorder=1)
    ax2.annotate("Base (sólida)", xy=(3.45, 81.0), ha="right",
                 va="top", color=NOTA).set_path_effects(halo)
    ax2.annotate("Alta sust. (rayada)", xy=(3.45, 72.0), ha="right", va="top",
                 color=TINTA).set_path_effects(halo)
    ax2.set_xticks(x, ["σcₘ/σy\n(×100)", "σlₘ/σy\n(×100)", "FEVD eₕ\n→ cₘ", "FEVD eₕ\n→ lₘ"])
    ax2.set_ylim(0.0, 88.0)
    ax2.set_ylabel("Razón ×100 / % var. (h=1)")
    ax2.set_title("B. Amplificación y peso doméstico")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_a4_produccion_domestica_ces.pdf")
    print(f"  [dato] HomeProd CES: base=(sc/sy={vb[0]/100:.3f}, sl/sy={vb[1]/100:.3f}, "
          f"FEVD_c={vb[2]:.1f}%, FEVD_l={vb[3]:.1f}%); "
          f"high=({vh[0]/100:.3f}, {vh[1]/100:.3f}, {vh[2]:.1f}%, {vh[3]:.1f}%)")


# ranura: ancha  usos: Slides04mav.tex (comparativa directa Datos vs. variantes RBC)
def fig_a4_rbc_vs_datos(refresh: bool = False) -> None:
    """A4-COMP. Datos de EE. UU. frente a cuatro modelos RBC bajo el filtro Hamilton (8,4)."""
    import json

    d = json.loads((DATA / "a4_rbc_momentos_extensiones.json").read_text(encoding="utf-8"))
    usa = d["datos"]["usa_fred_pc"]["hamilton"]
    mods = d["rbc_modelos"]
    claves = ["EUA", "RBC\n(ν=4)", "RBC\n(ν=1)", "Loterías\n(H-R)", "Multi-\nchoque"]
    registros = [
        usa,
        mods["rbc_div_nu4"]["hamilton"],
        mods["rbc_div_nu1"]["hamilton"],
        mods["rbc_hr_loterias"]["hamilton"],
        mods["rbc_multichoque"]["hamilton"],
    ]

    sc = [r["sc_sy"] for r in registros]
    sl = [r["sl_sy"] for r in registros]
    rcy = [r["corr_cy"] for r in registros]
    rpl = [r["corr_prod_l"] for r in registros]

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    x = np.arange(len(claves))
    w = 0.36
    ax1.bar(x - w / 2, sc, w, color=BARRA_COLORES[0], edgecolor=TINTA, lw=0.6, zorder=3)
    ax1.bar(x + w / 2, sl, w, color=BARRA_COLORES[2], hatch=BARRA_HATCH[1],
            edgecolor=TINTA, lw=0.6, zorder=3)
    for k in range(len(claves)):
        ax1.text(x[k] - w * 0.56, sc[k] + 0.025, f"{sc[k]:.2f}", ha="center",
                 va="bottom", fontsize=5.2, color=TINTA, zorder=5).set_path_effects(halo)
        ax1.text(x[k] + w * 0.56, sl[k] + 0.025, f"{sl[k]:.2f}", ha="center",
                 va="bottom", fontsize=5.2, color=TEXTO, zorder=5).set_path_effects(halo)
    ax1.annotate("Consumo (sólida) vs. Horas (rayada)", xy=(4.4, 1.25), xytext=(4.4, 1.25),
                 ha="right", va="top", fontsize=5.5, color=TINTA).set_path_effects(halo)
    ax1.set_xticks(x, claves)
    ax1.set_ylim(0.0, 1.32)
    ax1.set_ylabel("Volatilidad relativa al PIB")
    ax1.set_title("A. Volatilidad relativa (Ham.)")
    ax1.grid(axis="x", visible=False)

    ax2.axhline(0.0, color=SPINE, lw=0.8, zorder=2)
    ax2.bar(x - w / 2, rpl, w, color=BARRA_COLORES[1], edgecolor=TINTA, lw=0.6, zorder=3)
    ax2.bar(x + w / 2, rcy, w, color=BARRA_COLORES[3], hatch=BARRA_HATCH[0],
            edgecolor=TINTA, lw=0.6, zorder=3)
    for k in range(len(claves)):
        yoff_pl = 0.028 if rpl[k] >= 0 else -0.035
        va_pl = "bottom" if rpl[k] >= 0 else "top"
        ax2.text(x[k] - w * 0.56, rpl[k] + yoff_pl, f"{rpl[k]:.2f}", ha="center",
                 va=va_pl, fontsize=5.2, color=TINTA, zorder=5).set_path_effects(halo)
        ax2.text(x[k] + w * 0.56, rcy[k] + 0.028, f"{rcy[k]:.2f}", ha="center",
                 va="bottom", fontsize=5.2, color=NOTA, zorder=5).set_path_effects(halo)
    ax2.annotate("Oscura: corr(y/l, l)    Clara: corr(c, y)", xy=(2.0, -0.28),
                 xytext=(2.0, -0.28), ha="center", va="center",
                 fontsize=5.4, color=TEXTO).set_path_effects(halo)
    ax2.set_xticks(x, claves)
    ax2.set_ylim(-0.36, 1.15)
    ax2.set_ylabel("Correlación contemporánea")
    ax2.set_title("B. Comovimiento C, L y Y/L")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_a4_rbc_vs_datos.pdf")


# ranura: ancha  usos: Slides04mav.tex (extensiones monetarias MIU y CIA)
def fig_a4_monetario_miu_cia(refresh: bool = False) -> None:
    """A4-MON. IRFs ante +1% de crecimiento monetario: MIU frente a CIA Cooley-Hansen."""
    import json
    mon = json.loads((DATA / "a4_rbc_momentos_extensiones.json").read_text())["monetario_miu_cia"]
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha_baja"], layout="constrained")
    for ax, var, titulo in zip(axes, ("y", "l", "i_nom"), ("Producto", "Horas", "Tasa nominal")):
        for clave, nombre, estilo in zip(("miu_separable", "miu_complementos", "cia_persistente"),
                                          ("MIU separable", "MIU complementos", "CIA"),
                                          (S3, S2, S1)):
            serie = mon["irfs_em_1pct"][clave][var][:17]
            ax.plot(serie, label=nombre, **estilo)
        ax.axhline(0., color=SPINE, lw=.7)
        ax.set_title(titulo)
        ax.set_xlabel("Trimestres")
    axes[0].set_ylabel("Desviación (%)")
    axes[2].set_ylabel("Puntos porcentuales")
    etiquetar(axes[0], donde=4, nombres={"MIU complementos": "MIU compl.", "MIU separable": "MIU sep."}, fontsize=6.5, fuera=False)
    guardar(fig, "fig_a4_monetario_miu_cia.pdf")


# ranura: ancha  usos: Slides07mav.tex (Producción doméstica CES armonizada en notación B1)
def fig_b1_home_prod_ces(refresh: bool = False) -> None:
    """B1-HP. Producción doméstica CES en notación B1 (l_m, l_d, s, v)."""
    from matplotlib.ticker import MaxNLocator
    from puremacro.dsge import load_mod

    mod_path = BASE / "modelos/b1_home_prod_ces.mod"
    m_base = load_mod(mod_path)
    m_high = load_mod(mod_path, params={
        "chi": 0.5100, "eta": 0.4390, "s": 0.75, "v": -0.20,
    })

    H = 16
    irf_b = m_base.irf("e_m", H, size=0.01)
    irf_h = m_high.irf("e_m", H, size=0.01)
    cm_b = 100.0 * irf_b["cm"].to_numpy() / float(m_base.steady_state["cm"])
    cm_h = 100.0 * irf_h["cm"].to_numpy() / float(m_high.steady_state["cm"])
    ld_b = 100.0 * irf_b["l_d"].to_numpy() / float(m_base.steady_state["l_d"])
    ld_h = 100.0 * irf_h["l_d"].to_numpy() / float(m_high.steady_state["l_d"])
    t = np.arange(len(cm_b))

    def _stats(m):
        cov = m.theoretical_moments(hp_filter=1600).covariance
        ss = m.steady_state
        sy = np.sqrt(float(cov.loc["ym", "ym"])) / float(ss["ym"])
        sc = np.sqrt(float(cov.loc["cm", "cm"])) / float(ss["cm"])
        sl = np.sqrt(float(cov.loc["l_m", "l_m"])) / float(ss["l_m"])
        fv = m.fevd(horizons=(1,))
        fe_c = float(fv.loc[("cm", 1), "e_h"])
        fe_l = float(fv.loc[("l_m", 1), "e_h"])
        return 100.0 * sc / sy, 100.0 * sl / sy, fe_c, fe_l

    vb = _stats(m_base)
    vh = _stats(m_high)

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"],
                                   layout="constrained")

    ax1.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax1.plot(t, cm_h, color=TINTA, lw=1.7, ls="-", zorder=4)
    ax1.plot(t, cm_b, color=NOTA, lw=1.2, ls="--", zorder=3)
    ax1.plot(t, ld_b, color=NOTA, lw=1.2, ls="--", zorder=3)
    ax1.plot(t, ld_h, color=TINTA, lw=1.7, ls="-", zorder=4)

    ax1.annotate("$c_m$ alta sust. (s=.75)", xy=(4.0, cm_h[3]), xytext=(5.5, 1.98),
                 ha="left", va="bottom", color=TINTA, arrowprops=FLECHA,
                 zorder=6).set_path_effects(halo)
    ax1.annotate("$c_m$ base (s=.60)", xy=(5.0, cm_b[4]), xytext=(6.2, 0.50),
                 ha="left", va="top", color=NOTA, arrowprops=FLECHA,
                 zorder=6).set_path_effects(halo)
    ax1.annotate("$l_d$ base (hogar)", xy=(5.0, ld_b[4]),
                 xytext=(5.5, -0.34), ha="left", va="bottom", color=NOTA,
                 arrowprops=FLECHA, zorder=6).set_path_effects(halo)
    ax1.annotate("$l_d$ alta sust.", xy=(4.0, ld_h[3]), xytext=(6.0, -1.68),
                 ha="left", va="top", color=TINTA, arrowprops=FLECHA,
                 zorder=6).set_path_effects(halo)
    ax1.set_xlim(-0.4, H + 0.4)
    ax1.set_ylim(-1.95, 2.35)
    ax1.xaxis.set_major_locator(MaxNLocator(5))
    ax1.set_xlabel("Trimestres")
    ax1.set_ylabel("Desviación (% EE)")
    ax1.set_title("A. Choque +1% mercado ($e_m$)")

    x = np.arange(4)
    w = 0.34
    ax2.bar(x - w / 2, vb, w, color=BARRA_COLORES[1], edgecolor=TINTA, lw=0.6, zorder=3)
    ax2.bar(x + w / 2, vh, w, color=BARRA_COLORES[3], hatch=BARRA_HATCH[1],
            edgecolor=TINTA, lw=0.6, zorder=3)
    for k in range(4):
        ax2.text(x[k] - w / 2, vb[k] + 1.4, f"{vb[k]:.0f}", ha="center",
                 va="bottom", color=NOTA, zorder=5)
        ax2.text(x[k] + w / 2, vh[k] + 1.4, f"{vh[k]:.0f}", ha="center",
                 va="bottom", color=TINTA, zorder=5)
    ax2.axvline(1.5, color=SPINE, lw=0.75, ls="--", zorder=1)
    ax2.annotate("Base s=.60 (sólida)", xy=(3.45, 91.0), ha="right",
                 va="top", fontsize=5.8, color=NOTA).set_path_effects(halo)
    ax2.annotate("Alta sust. s=.75 (rayada)", xy=(3.45, 81.5), ha="right",
                 va="top", fontsize=5.8, color=TINTA).set_path_effects(halo)
    ax2.set_xticks(x, ["σcₘ/σy\n(×100)", "σlₘ/σy\n(×100)", "FEVD eₕ\n→ cₘ", "FEVD eₕ\n→ lₘ"])
    ax2.set_ylim(0.0, 96.0)
    ax2.set_ylabel("Razón ×100 / % var. (h=1)")
    ax2.set_title("B. Volatilidad y FEVD hogar")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_b1_home_prod_ces.pdf")


# ranura: ancha  usos: Slides07mav.tex (SOE completo: FEVD + IRFs fiscales)
def fig_b1_soe_impulse_fevd(refresh: bool = False) -> None:
    """B1-S. Descomposición de varianza y política fiscal en el SOE completo."""
    from matplotlib.ticker import MaxNLocator
    from puremacro.dsge import load_mod

    m_ric = load_mod(BASE / "modelos/b1_soe_completo.mod", params={"omega": 0.0})
    m_tnk = load_mod(BASE / "modelos/b1_soe_completo.mod")
    fv = m_tnk.fevd(horizons=(1,))
    vars_f = ["y", "c", "i", "tby"]
    etq_f = ["y", "c", "i", "tb/y"]
    shocks = [("e_a", "PTF eₐ"), ("e_p", "Spread eₚ"), ("e_tau", "Imp. eτ"), ("e_g", "Gasto eg")]

    H = 10
    ir_tau = m_tnk.irf("e_tau", H, size=0.005)
    ir_ric = m_ric.irf("e_tau", H, size=0.005)
    ir_g = m_tnk.irf("e_g", H, size=0.0012)
    t = np.arange(len(ir_tau))
    ss = m_tnk.steady_state
    ss_r = m_ric.steady_state
    c_tau = 100.0 * ir_tau["c"].to_numpy() / float(ss["c"])
    y_tau = 100.0 * ir_tau["y"].to_numpy() / float(ss["y"])
    c_ric = 100.0 * ir_ric["c"].to_numpy() / float(ss_r["c"])
    i_g = 100.0 * ir_g["i"].to_numpy() / float(ss["i"])
    c_g = 100.0 * ir_g["c"].to_numpy() / float(ss["c"])

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    ypos = np.arange(len(vars_f))[::-1]
    left = np.zeros(len(vars_f))
    for k, (sh, nombre) in enumerate(shocks):
        vals = np.array([float(fv.loc[(v, 1), sh]) for v in vars_f])
        ax1.barh(ypos, vals, left=left, height=0.52, color=BARRA_COLORES[k],
                 hatch=BARRA_HATCH[k], edgecolor=TINTA, lw=0.6, zorder=3)
        for row, v in enumerate(vals):
            if v >= 9.0:
                ax1.text(left[row] + v / 2.0, ypos[row], f"{v:.0f}%",
                         ha="center", va="center", fontsize=6.5,
                         color=FONDO if k == 0 else TINTA, zorder=5)
        left += vals
    ax1.set_yticks(ypos, etq_f)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Participación en FEVD a h=1 (%)")
    titular(ax1, "A. FEVD del SOE completo", "PTF | Spread | Imp. | Gasto")
    ax1.grid(axis="y", visible=False)

    ax2.axhline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax2.plot(t, c_tau, **S1, zorder=4)
    ax2.plot(t, y_tau, **S2, zorder=3)
    ax2.plot(t, c_ric, color=NOTA, lw=1.0, ls=":", zorder=2)
    ax2.plot(t, i_g, **S3, zorder=3)
    ax2.plot(t, c_g, color=TEXTO, lw=1.1, ls=(0, (3, 1.5, 1, 1.5)), zorder=3)
    ax2.annotate(menos(f"c (eτ): {c_tau[0]:+.2f}%"), xy=(1.0, c_tau[1]), xytext=(2.8, 0.39),
                 ha="left", va="bottom", color=TINTA, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate(menos(f"y (eτ): {y_tau[0]:+.2f}%"), xy=(2.0, y_tau[2]), xytext=(4.0, 0.17),
                 ha="left", va="bottom", color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("Ricard. ω=0", xy=(6.5, 0.0), xytext=(5.6, 0.07),
                 ha="left", va="bottom", color=NOTA).set_path_effects(halo)
    ax2.annotate(menos(f"c (eg): {c_g[0]:+.2f}%"), xy=(5.0, c_g[5]), xytext=(5.5, -0.04),
                 ha="left", va="top", color=NOTA, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate(menos(f"i (eg): {i_g[0]:+.2f}%"), xy=(2.5, i_g[2]), xytext=(3.8, -0.40),
                 ha="left", va="bottom", color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax2.set_xlim(-0.3, H + 0.3)
    ax2.set_ylim(-0.44, 0.62)
    ax2.xaxis.set_major_locator(MaxNLocator(4))
    ax2.set_xlabel("Trimestres")
    ax2.set_ylabel("Desviación (% EE)")
    ax2.set_title("B. Política fiscal (HtM)")

    guardar(fig, "fig_b1_soe_impulse_fevd.pdf")


# ranura: ancha  usos: Slides07mav.tex (IRFs Cho-Cooley vs Labor hoarding + trabajo)
def fig_b1_trabajo_comparado(refresh: bool = False) -> None:
    """IRFs ante choque PTF (+0.7%): Cho-Cooley dos márgenes vs Labor Hoarding."""
    from puremacro.dsge import load_mod

    H = 12
    sig = 0.007
    m_cc = load_mod(BASE / "modelos/b1_cho_cooley.mod")
    m_hr = load_mod(BASE / "modelos/b1_cho_cooley.mod", params={"sigma_e": 0.0, "sigma_h": 1e5, "psi": 0.0})
    m_lh = load_mod(BASE / "modelos/b1_labor_hoarding.mod", params={"psi": 0.33})

    ir_cc = m_cc.irf("e_a", H, size=sig)
    ir_hr = m_hr.irf("e_a", H, size=sig)
    ir_lh = m_lh.irf("e_a", H, size=sig)
    t = np.arange(len(ir_cc))
    sc_cc = lambda v: 100.0 * ir_cc[v].to_numpy() / float(m_cc.steady_state[v])
    sc_hr = lambda v: 100.0 * ir_hr[v].to_numpy() / float(m_hr.steady_state[v])
    sc_lh = lambda v: 100.0 * ir_lh[v].to_numpy() / float(m_lh.steady_state[v])

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    y_cc, e_cc, h_cc = sc_cc("y"), sc_cc("n"), sc_cc("h")
    l_hr = sc_hr("l")
    ax1.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax1.plot(t, y_cc, **S1, zorder=4)
    ax1.plot(t, e_cc, **S2, zorder=3)
    ax1.plot(t, h_cc, **S3, zorder=3)
    ax1.plot(t, l_hr, **S4, zorder=2)
    ax1.annotate("y", xy=(2, y_cc[2]), xytext=(3.2, 1.38), color=TINTA, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("H Hansen–R.", xy=(1.5, l_hr[1]), xytext=(3.8, 0.92), color=TEXTO, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("e empleo", xy=(4, e_cc[4]), xytext=(5.5, 0.44), color=TEXTO, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("h jornada", xy=(7, h_cc[7]), xytext=(6.6, 0.14), color=NOTA, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax1.set_xlim(-0.3, H + 0.3)
    ax1.set_ylim(-0.15, 2.02)
    ax1.set_xlabel("Trimestres")
    ax1.set_ylabel("Desviación (% EE)")
    ax1.set_title("A. Cho–Cooley: dos márgenes")

    y_lh = sc_lh("y")
    e_act_lh = np.r_[0.0, sc_lh("n")[:-1]]
    h_lh, s_lh, pr_lh = sc_lh("h"), sc_lh("s"), sc_lh("prod_obs")
    ax2.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax2.plot(t, y_lh, **S1, zorder=4)
    ax2.plot(t, e_act_lh, **S2, zorder=3)
    ax2.plot(t, h_lh, **S3, zorder=3)
    ax2.plot(t, s_lh, **S4, zorder=3)
    ax2.plot(t, pr_lh, color=NOTA, lw=1.1, ls=(0, (10, 3)), zorder=2)
    ax2.annotate("y (+1.81%)", xy=(0.8, y_lh[1]), xytext=(2.4, 1.66), color=TINTA, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("e activo (0→+1.28%)", xy=(1.0, e_act_lh[1]), xytext=(2.8, 1.22), color=TEXTO, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("Y/H (+1.09%)", xy=(0.3, pr_lh[0]), xytext=(2.2, 0.62), color=NOTA, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("h (+0.72%)", xy=(0.05, h_lh[0]), xytext=(2.5, 0.18), color=TEXTO, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("s (+0.58%)", xy=(1.5, s_lh[1]), xytext=(3.8, -0.32), color=NOTA, ha="left",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax2.set_xlim(-0.3, H + 0.3)
    ax2.set_ylim(-0.38, 2.02)
    ax2.set_xlabel("Trimestres")
    ax2.set_title("B. Hoarding + semana cap.")

    guardar(fig, "fig_b1_trabajo_comparado.pdf")


# ranura: ancha  usos: Slides07mav.tex (GARCH Fernald + GIRF orden 3 incertidumbre)
def fig_b1_incertidumbre_garch_irf(refresh: bool = False) -> None:
    """Volatilidad GARCH(1,1) en PTF de Fernald y GIRF a orden 3 en modelo convexo."""
    import matplotlib.dates as mdates
    from scripts.momentos_capital_b1 import incertidumbre_garch_y_dsge

    garch_df, series_garch, girf_pct, _ = incertidumbre_garch_y_dsge()
    s_raw = series_garch["dtfp"].dropna()
    s_uti = series_garch["dtfp_util"].dropna()

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    ax1.plot(s_raw.index, s_raw.to_numpy(), **S1, zorder=4)
    ax1.plot(s_uti.index, s_uti.to_numpy(), **S2, zorder=3)
    ax1.annotate("PTF bruta\n(α=0.22, p=0.03)", xy=(pd.Timestamp("2020-04-01"), float(s_raw.loc["2020-04-01"])),
                 xytext=(pd.Timestamp("1995-01-01"), 6.2), color=TINTA, ha="right",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("Ajustada por uso\n(α=0.00)", xy=(pd.Timestamp("1998-01-01"), float(s_uti.loc["1998-01-01"])),
                 xytext=(pd.Timestamp("1978-01-01"), 1.25), color=TEXTO, ha="center",
                 arrowprops=FLECHA).set_path_effects(halo)
    ax1.xaxis.set_major_locator(mdates.YearLocator(20))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.set_ylim(0.95, 8.2)
    ax1.set_ylabel("Volatilidad condicional (% anual.)")
    ax1.set_xlabel("Trimestre (1947–2026)")
    ax1.set_title("A. AR(1)–GARCH(1,1) en PTF de EUA")

    t = girf_pct.index.to_numpy()
    ax2.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax2.plot(t, 100.0 * girf_pct["i"].to_numpy(), **S1, zorder=4)
    ax2.plot(t, 100.0 * girf_pct["y"].to_numpy(), **S2, zorder=3)
    ax2.plot(t, 100.0 * girf_pct["c"].to_numpy(), **S3, zorder=3)
    ax2.annotate(menos("i (−0.040% en h=8)"), xy=(8, 100 * girf_pct.loc[8, "i"]), xytext=(6.2, -3.1),
                 color=TINTA, ha="left", arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate(menos("y (−0.016%)"), xy=(10, 100 * girf_pct.loc[10, "y"]), xytext=(9.2, -1.2),
                 color=TEXTO, ha="left", arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("c", xy=(5, 100 * girf_pct.loc[5, "c"]), xytext=(2.0, -2.5),
                 color=NOTA, ha="left", arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("Sin banda (S,s), efecto < 0.05%", xy=(0.04, 0.96), xycoords="axes fraction",
                 ha="left", va="top", color=NOTA).set_path_effects(halo)
    ax2.set_xlim(-0.3, 16.3)
    ax2.set_ylim(-4.9, 1.3)
    ax2.set_xlabel("Trimestres")
    ax2.set_ylabel("GIRF orden 3 (pb de EE)")
    ax2.set_title("B. Choque 2× σₐ (CEE convexo)")

    guardar(fig, "fig_b1_incertidumbre_garch_irf.pdf")


# ranura: ancha  usos: Slides07mav.tex (Apéndice empresas heterogéneas no convexas)
def fig_b1_empresas_ss(refresh: bool = False) -> None:
    """Política (S,s) con costos no convexos y salto de inacción ante incertidumbre."""
    from scripts.empresas_heterogeneas_b1 import experimento_incertidumbre

    base, _, incert, resumen, impacto = experimento_incertidumbre()
    k = base["k_grid"]
    k_star = k / base["k_agg"]
    z_hi = -2
    z_md = len(base["z_grid"]) // 2

    pol_b_hi = 100.0 * (base["prob_adj"][:, z_hi] * base["ik_adj"][:, z_hi])
    pol_i_hi = 100.0 * (incert["prob_adj"][:, z_hi] * incert["ik_adj"][:, z_hi])
    pol_b_md = 100.0 * (base["prob_adj"][:, z_md] * base["ik_adj"][:, z_md])
    idx_hi = int(np.argmin(np.abs(k_star - 1.35)))
    idx_in = int(np.argmin(np.abs(k_star - 1.25)))

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    ax1.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax1.plot(k_star, pol_b_hi, **S1, zorder=4)
    ax1.plot(k_star, pol_i_hi, **S2, zorder=3)
    ax1.plot(k_star, pol_b_md, **S3, zorder=3)
    ax1.annotate("z alto, base", xy=(k_star[idx_hi], pol_b_hi[idx_hi]), xytext=(1.75, 48.0),
                 color=TINTA, arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("z alto, mayor σ", xy=(k_star[idx_in], pol_i_hi[idx_in]), xytext=(1.65, 25.0),
                 color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("z medio: banda (S,s)", xy=(1.55, 0.0), xytext=(1.62, -16.0),
                 color=NOTA, arrowprops=FLECHA).set_path_effects(halo)
    ax1.set_xlim(0.35, 3.2)
    ax1.set_ylim(-22, 68)
    ax1.set_xlabel("Capital relativo (k / K)")
    ax1.set_ylabel("Tasa esperada E[I/k] (%)")
    ax1.set_title("A. Banda de inacción (S,s)")

    etq = ["Inacción\n|I/K|<1%", "Pico pos.\nI/K>20%", "Media\nI/K", "AR(1)×100\nI/K"]
    def _vec(col):
        s = resumen[col]
        return [float(s.iloc[0]), float(s.iloc[1]), float(s.iloc[3]), 100.0 * float(s.iloc[4])]
    v_dat = _vec("Datos CH (2006)")
    v_mix = _vec("Mixto no convexo")
    v_cua = _vec("Solo cuadrático")

    x = np.arange(len(etq))
    w = 0.25
    for idx, (lab, vec, col, hat) in enumerate([
        ("Empírico", v_dat, BARRA_COLORES[0], BARRA_HATCH[0]),
        ("No convexo", v_mix, BARRA_COLORES[1], BARRA_HATCH[1]),
        ("Cuadrático", v_cua, BARRA_COLORES[2], BARRA_HATCH[2]),
    ]):
        ax2.bar(x + (idx - 1) * w, vec, w, color=col, hatch=hat, edgecolor=TINTA, lw=0.6, zorder=3)
    ax2.annotate(
        menos(f"Choque de incertidumbre:\nInacción: {impacto['inaccion_base_pct']:.1f}% → {impacto['inaccion_incert_pct']:.1f}%\n"
              f"ΔI impacto: {impacto['caida_i_impacto_pct']:+.1f}%"),
        xy=(0.98, 0.98), xycoords="axes fraction", ha="right", va="top", color=TINTA,
    ).set_path_effects(halo)
    ax2.annotate("Sólido: Empírico\nRayado: Mixto (S,s)\nPunteado: Cuadrático",
                 xy=(0.56, 0.65), xycoords="axes fraction", ha="center", va="top", color=NOTA)
    ax2.set_xticks(x, etq)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Porcentaje (%)")
    ax2.set_title("B. Micro y wait-and-see")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_b1_empresas_ss.pdf")


# ranura: ancha  usos: Slides07mav.tex (SOE SGU calibrado phi_k=5.3)
def fig_b1_soe_sgu_irf(refresh: bool = False) -> None:
    """IRFs de SGU calibrado (phi_k=5.3) vs sin fricciones y cierre psi_d."""
    from puremacro.dsge import load_mod

    H = 12
    m_base = load_mod(BASE / "modelos/b1_soe_sgu.mod")
    m_bajo = load_mod(BASE / "modelos/b1_soe_sgu.mod", params={"phi_k": 1.0})
    m_alta = load_mod(BASE / "modelos/b1_soe_sgu.mod", params={"psi_d": 2.0})
    sig = 0.00846
    ir_b = m_base.irf("e_a", H, size=sig)
    ir_s = m_bajo.irf("e_a", H, size=sig)
    ir_a = m_alta.irf("e_a", H, size=sig)
    t = np.arange(len(ir_b))
    pct = lambda ir, m, v: 100.0 * ir[v].to_numpy() / float(m.steady_state[v])

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    y_b, c_b, i_b = pct(ir_b, m_base, "y"), pct(ir_b, m_base, "c"), pct(ir_b, m_base, "i")
    ax1.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax1.plot(t, i_b, **S1, zorder=4)
    ax1.plot(t, y_b, **S2, zorder=3)
    ax1.plot(t, c_b, **S3, zorder=3)
    ax1.annotate("i (+3.44%)", xy=(1, i_b[1]), xytext=(2.8, 3.1), color=TINTA, arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("y (+1.46%)", xy=(4, y_b[4]), xytext=(5.5, 1.72), color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("c (+1.07%)", xy=(6, c_b[6]), xytext=(6.2, 0.45), color=NOTA, arrowprops=FLECHA).set_path_effects(halo)
    ax1.set_xlim(-0.3, H + 0.3)
    ax1.set_ylim(-0.2, 3.9)
    ax1.set_xlabel("Trimestres")
    ax1.set_ylabel("Desviación (% EE)")
    ax1.set_title("A. SGU calibrado (φₖ=5.3)")

    tb_b = 100.0 * ir_b["tby"].to_numpy()
    tb_s = 100.0 * ir_s["tby"].to_numpy()
    tb_a = 100.0 * ir_a["tby"].to_numpy()
    ax2.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax2.plot(t, tb_b, **S1, zorder=4)
    ax2.plot(t, tb_s, **S2, zorder=3)
    ax2.plot(t, tb_a, **S3, zorder=3)
    y_min = min(-0.95, float(tb_s.min()) - 0.12)
    ax2.annotate(menos(f"Bajo ajuste φₖ=1\n({tb_s[0]:+.2f} pp)"), xy=(0.5, tb_s[0] * 0.7), xytext=(2.6, y_min + 0.14),
                 color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate(menos(f"Base φₖ=5.3\n({tb_b[0]:+.2f} pp)"), xy=(1.0, tb_b[1]), xytext=(3.8, -0.45),
                 color=TINTA, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("Cierre fuerte ψd=2", xy=(3.0, tb_a[3]), xytext=(4.2, 0.15),
                 color=NOTA, arrowprops=FLECHA).set_path_effects(halo)
    ax2.set_xlim(-0.3, H + 0.3)
    ax2.set_ylim(y_min, 0.35)
    ax2.set_xlabel("Trimestres")
    ax2.set_ylabel("Balanza comercial (pp PIB)")
    ax2.set_title("B. Balanza: ajuste vs. cierre")

    guardar(fig, "fig_b1_soe_sgu_irf.pdf")


# ranura: ancha  usos: Slides07mav.tex (SOE completo: PTF + spread contracíclico + wkcap)
def fig_b1_soe_completo_irf(refresh: bool = False) -> None:
    """IRFs en b1_soe_completo.mod: spread contracíclico en PTF y capital de trabajo en spread."""
    from puremacro.dsge import load_mod

    H = 12
    m_full = load_mod(BASE / "modelos/b1_soe_completo.mod")
    m_exog = load_mod(BASE / "modelos/b1_soe_completo.mod", params={"eta_a": 0.0})
    m_zwk0 = load_mod(BASE / "modelos/b1_soe_completo.mod", params={"zeta": 0.0})

    ir_fa = m_full.irf("e_a", H, size=0.00680)
    ir_ea = m_exog.irf("e_a", H, size=0.00680)
    ir_fp = m_full.irf("e_p", H, size=0.00434)
    ir_0p = m_zwk0.irf("e_p", H, size=0.00434)
    t = np.arange(len(ir_fa))
    pct = lambda ir, m, v: 100.0 * ir[v].to_numpy() / float(m.steady_state[v])

    halo = _halo(FONDO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    c_fa, y_fa, tb_fa = pct(ir_fa, m_full, "c"), pct(ir_fa, m_full, "y"), 100.0 * ir_fa["tby"].to_numpy()
    c_ea = pct(ir_ea, m_exog, "c")
    ax1.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax1.plot(t, c_fa, **S1, zorder=4)
    ax1.plot(t, y_fa, **S2, zorder=3)
    ax1.plot(t, c_ea, **S3, zorder=3)
    ax1.plot(t, tb_fa, color=NOTA, lw=1.2, ls=":", zorder=2)
    ax1.annotate("c (ηₐ=0.25): +1.48%", xy=(2, c_fa[2]), xytext=(2.4, 1.74),
                 color=TINTA, arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("y (+1.28%)", xy=(4, y_fa[4]), xytext=(5.5, 1.24),
                 color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("c (ηₐ=0): +1.06%", xy=(2, c_ea[2]), xytext=(3.6, 0.65),
                 color=NOTA, arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate(menos("tb/y (−0.73 pp)"), xy=(1, tb_fa[1]), xytext=(3.0, -0.68),
                 color=NOTA, arrowprops=FLECHA).set_path_effects(halo)
    ax1.set_xlim(-0.3, H + 0.3)
    ax1.set_ylim(-0.92, 2.02)
    ax1.set_xlabel("Trimestres")
    ax1.set_ylabel("% EE / pp del PIB")
    ax1.set_title("A. Choque PTF: spread ηₐ")

    y_fp, c_fp, i_fp, tb_fp = pct(ir_fp, m_full, "y"), pct(ir_fp, m_full, "c"), pct(ir_fp, m_full, "i"), 100.0 * ir_fp["tby"].to_numpy()
    y_0p = pct(ir_0p, m_zwk0, "y")
    ax2.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
    ax2.plot(t, y_fp, **S1, zorder=4)
    ax2.plot(t, y_0p, **S2, zorder=3)
    ax2.plot(t, c_fp, **S3, zorder=3)
    ax2.plot(t, tb_fp, **S4, zorder=3)
    ax2.plot(t, i_fp, color=TEXTO, lw=1.0, ls=(0, (8, 2)), zorder=2)
    ax2.annotate(menos("tb/y (+0.85 pp)"), xy=(0.4, tb_fp[0]), xytext=(2.8, 0.80),
                 color=TINTA, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("y (ζ=0): 0 en t=0", xy=(0.4, y_0p[0]), xytext=(3.6, 0.32),
                 color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate(menos("y (ζ=1): −0.30%"), xy=(1.2, y_fp[1]), xytext=(4.8, -0.72),
                 color=TINTA, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate(menos("c (−0.67%)"), xy=(1.5, c_fp[1]), xytext=(3.6, -1.42),
                 color=NOTA, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate(menos("i (−3.10%)"), xy=(0.6, i_fp[0]), xytext=(2.5, -2.75),
                 color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax2.set_xlim(-0.3, H + 0.3)
    ax2.set_ylim(-3.35, 1.22)
    ax2.set_xlabel("Trimestres")
    ax2.set_title("B. Spread (+43 pb)")

    guardar(fig, "fig_b1_soe_completo_irf.pdf")


# ranura: completa  usos: Slides07mav.tex (México 1982 vs 1995 crisis)
def fig_b1_mex_crisis_82_95(refresh: bool = False) -> None:
    """Compara la crisis de la deuda de 1982-1987 y el Tequila de 1995 en México."""
    from scripts.momentos_soe_b1 import mexico_crisis_82_95

    mex = mexico_crisis_82_95()
    v1 = mex.loc[1980:1988]
    v2 = mex.loc[1992:1997]

    halo = _halo(FONDO)
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=LAMINA["completa"], sharey="row", layout="constrained")

    for ax, sub, tit in ((ax1, v1, "A1. Deuda (1980–1988)"),
                         (ax2, v2, "B1. Tequila (1992–1997)")):
        yrs = sub.index.to_numpy()
        ax.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
        ax.plot(yrs, sub["g_y"], **S1, marker="o", ms=3.0, zorder=4)
        ax.plot(yrs, sub["g_i"], **S2, marker="s", ms=2.6, zorder=3)
        ax.set_xticks(yrs, [f"'{str(y)[2:]}" for y in yrs], fontsize=6.5)
        ax.set_title(tit)
    ax1.annotate("PIB (−4.6% en 83)", xy=(1983, float(v1.loc[1983, "g_y"])), xytext=(1985.3, 14.5),
                 color=TINTA, ha="center", arrowprops=FLECHA).set_path_effects(halo)
    ax1.annotate("Inv. (−28.3%)", xy=(1983, float(v1.loc[1983, "g_i"])), xytext=(1984.5, -28.0),
                 color=TEXTO, arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("PIB (−5.9% → +6.2%)", xy=(1995, float(v2.loc[1995, "g_y"])), xytext=(1993.3, -15.0),
                 color=TINTA, ha="center", arrowprops=FLECHA).set_path_effects(halo)
    ax2.annotate("Inv. (−33.9%)", xy=(1995, float(v2.loc[1995, "g_i"])), xytext=(1993.1, -33.0),
                 color=TEXTO, ha="center", arrowprops=FLECHA).set_path_effects(halo)
    ax1.set_ylim(-39, 24)
    ax1.set_ylabel("Crec. real anual (%)")

    for ax, sub, tit in ((ax3, v1, "A2. TB/Y (+12.3 pp, 81–83)"),
                         (ax4, v2, "B2. TB/Y (+5.7 pp, 94–95)")):
        yrs = sub.index.to_numpy()
        ax.axhline(0.0, color=SPINE, lw=0.75, ls=":", zorder=1)
        ax.bar(yrs, sub["tby"], width=0.58, color=[BARRA_COLORES[0] if val > 0 else BARRA_COLORES[2] for val in sub["tby"]],
               edgecolor=TINTA, lw=0.6, zorder=3)
        for yr, val in zip(yrs, sub["tby"]):
            ax.text(yr, val + (0.45 if val >= 0 else -0.55), menos(f"{val:+.1f}"),
                    ha="center", va="bottom" if val >= 0 else "top", fontsize=6.5, color=TEXTO)
        ax.set_xticks(yrs, [f"'{str(y)[2:]}" for y in yrs], fontsize=6.5)
        ax.set_title(tit)
        ax.grid(axis="x", visible=False)
    ax3.set_ylim(-6.0, 12.2)
    ax3.set_ylabel("Balanza TB/Y (% PIB)")

    guardar(fig, "fig_b1_mex_crisis_82_95.pdf")


_USO = ("uso: figuras_curso.py [--vivo] [--refresh] [--solo|--figura NOMBRE]\n"
        "                       [--listar] [--verificar-datos]\n"
        "                       [--congelar-datos [PAQUETE]] [--ayuda]")

#: Banderas que la línea de órdenes acepta. Se valida contra esta lista en vez
#: de ignorar lo que no se reconoce: `--figura X` (que no existía) caía antes
#: por el hueco y se convertía en «genera las 89 figuras», que es exactamente
#: lo que no querías cuando pediste una.
_BANDERAS = {"--vivo", "--refresh", "--solo", "--figura", "--listar",
             "--verificar-datos", "--congelar-datos", "--ayuda", "-h", "--help"}
#: Las que consumen el argumento siguiente.
_BANDERAS_CON_VALOR = {"--solo", "--figura", "--congelar-datos"}


def _halo(color, lw: float = 2.5):
    """Trazo del color de fondo alrededor de un texto: lo separa de una banda
    rayada o de una barra con hatching sin tapar el dibujo con una caja."""
    from matplotlib import patheffects
    return [patheffects.withStroke(linewidth=lw, foreground=color)]


def _nombrar_linea(ax, linea, x, *, arriba=True, nombre=None, ha="center",
                   dx=None):
    """Escribe el nombre de una línea junto a ella en ``x`` (unidades de
    datos), encima (``arriba``) o debajo, centrado o extendiéndose hacia la
    derecha (``ha="left"``) o la izquierda. Sustituye a la leyenda en los
    paneles donde ``etiquetar`` no puede elegir el lado; color de la serie
    (nunca más claro que NOTA) y halo del color de la tarjeta, como
    ``etiquetar``."""
    from matplotlib import patheffects
    xs = np.asarray(linea.get_xdata(), dtype=float)
    ys = np.asarray(linea.get_ydata(), dtype=float)
    y = float(np.interp(x, xs, ys))
    if dx is None:
        dx = {"left": 2.5, "right": -2.5}.get(ha, 0.0)
    t = ax.annotate(nombre or str(linea.get_label()), xy=(x, y),
                    xytext=(dx, 2.5 if arriba else -2.5),
                    textcoords="offset points", ha=ha,
                    va="bottom" if arriba else "top",
                    color=_nbstyle._color_legible(linea.get_color()),
                    zorder=linea.get_zorder() + 0.5)
    t.set_path_effects([patheffects.withStroke(linewidth=3.0, foreground=FONDO)])
    return t


def _b1_rotular(ax, spec, *, nombres=None):
    """Etiquetas directas a mano para los paneles pequeños de ``_b1_grid``
    (a tamaño de lámina una etiqueta de 8 pt mide ~13 % del alto del panel,
    así que la colocación automática de ``etiquetar`` apila las etiquetas
    donde las curvas van juntas).

    ``spec`` = {etiqueta_de_la_serie: pos}. ``pos`` = (x, lado[, ha]) escribe
    la etiqueta en la curva en x (trimestres): ``lado`` "arriba"/"abajo" la
    pone sobre/bajo la línea con 2 pt de aire; "centro" la pone SOBRE la línea
    con halo del color de la tarjeta, de modo que la etiqueta interrumpe su
    propia curva (como ``clabel``). ``ha="left"`` arranca el texto en x, para
    tramos empinados donde un texto centrado quedaría cruzado por la propia
    línea. ``pos`` = "fin" la escribe fuera del eje, a la derecha del último
    punto; las de "fin" se apartan verticalmente ≥1.15 líneas, se mantienen
    dentro del alto del eje y cada una lleva una guía fina hasta su curva —
    es la salida cuando las curvas convergen. ``nombres`` renombra."""
    from matplotlib import patheffects
    from matplotlib.font_manager import FontProperties
    lineas = {str(ln.get_label()): ln for ln in ax.get_lines()
              if not str(ln.get_label()).startswith("_")}
    # las etiquetas van al tamaño del perfil (font.size); el número solo hace
    # falta para la geometría del abanico de "fin"
    fontsize = FontProperties(size=plt.rcParams["font.size"]).get_size_in_points()
    halo = [patheffects.withStroke(linewidth=3.0, foreground=FONDO)]
    finales = []
    for lab, pos in spec.items():
        ln = lineas[lab]
        texto = (nombres or {}).get(lab, lab)
        color = _nbstyle._color_legible(ln.get_color())
        if pos == "fin":
            finales.append((ln, texto, color))
            continue
        x, lado = pos[0], pos[1]
        ha = pos[2] if len(pos) > 2 else "center"
        xd = np.asarray(ln.get_xdata(), dtype=float)
        yd = np.asarray(ln.get_ydata(), dtype=float)
        y = float(np.interp(x, xd, yd))
        dy, va = {"arriba": (2.0, "bottom"), "abajo": (-2.0, "top"),
                  "centro": (0.0, "center")}[lado]
        t = ax.annotate(texto, xy=(x, y), xytext=(0.0, dy), textcoords="offset points",
                        ha=ha, va=va, color=color,
                        annotation_clip=False, zorder=ln.get_zorder() + 0.5)
        t.set_path_effects(halo)
    if not finales:
        return
    fig = ax.figure
    fig.canvas.draw()
    px = fontsize * fig.dpi / 72.0
    tr = ax.transData
    puntos = []
    for ln, texto, color in finales:
        xd = np.asarray(ln.get_xdata(), dtype=float)
        yd = np.asarray(ln.get_ydata(), dtype=float)
        puntos.append((float(xd[-1]), float(yd[-1])))
    ys = np.array([tr.transform(p)[1] for p in puntos])
    orden = np.argsort(ys)
    minsep = 1.15 * px
    ylab = ys.copy()
    for _ in range(50):
        movido = False
        for i, j in zip(orden[:-1], orden[1:]):
            if ylab[j] - ylab[i] < minsep:
                d = (minsep - (ylab[j] - ylab[i])) / 2.0
                ylab[i] -= d; ylab[j] += d; movido = True
        if not movido:
            break
    # el abanico no sale del alto del eje
    y0 = tr.transform((puntos[0][0], ax.get_ylim()[0]))[1] + 0.6 * px
    y1 = tr.transform((puntos[0][0], ax.get_ylim()[1]))[1] - 0.6 * px
    if ylab.min() < y0:
        ylab += y0 - ylab.min()
    if ylab.max() > y1:
        ylab -= ylab.max() - y1
    for (ln, texto, color), (xe, ye), yl, ye_px in zip(finales, puntos, ylab, ys):
        ax.annotate(texto, xy=(xe, ye), xytext=(8.0, (yl - ye_px) * 72.0 / fig.dpi),
                    textcoords="offset points", ha="left", va="center",
                    color=color, annotation_clip=False,
                    zorder=ln.get_zorder() + 0.5,
                    arrowprops=dict(arrowstyle="-", color=SPINE, lw=0.6,
                                    shrinkA=0.0, shrinkB=1.5, relpos=(0.0, 0.5)))


def _fevd_lp_barras(ax, x, cuota, ancho, nombre_choque, *, nombre_xy,
                    flecha_k, etiqueta_lado: bool = False) -> None:
    """Barras apiladas a 100 % de una FEVD-LP: el choque observado abajo
    (oscuro) y «otros choques» arriba (claro). La cuota del choque se escribe
    sobre su segmento; los dos segmentos se nombran con texto (el claro,
    dentro; el oscuro —demasiado bajo para albergar texto— con una nota y
    flecha al segmento de la barra ``flecha_k``).

    ``etiqueta_lado`` escribe la cuota JUNTO a la esquina superior derecha de
    su barra, a su misma altura, en vez de encima: es la salida cuando el
    panel lleva una línea de referencia horizontal que, con la cifra encima
    de la barra, la cruzaría."""
    from matplotlib import patheffects
    ax.bar(x, cuota, ancho, color=BARRA_GRIS[0], hatch=BARRA_HATCH[0],
           edgecolor=FONDO, linewidth=0.8)
    ax.bar(x, 100 - cuota, ancho, bottom=cuota, color=BARRA_GRIS[2],
           edgecolor=FONDO, linewidth=0.8)
    halo = [patheffects.withStroke(linewidth=2.5, foreground=FONDO)]
    for xi, c in zip(x, cuota):
        if etiqueta_lado:
            t = ax.text(xi + ancho / 2 + 0.06, c, f"{c:.0f}", ha="left",
                        va="center", color=TINTA, zorder=5)
        else:
            t = ax.text(xi, c + 1.2, f"{c:.0f}", ha="center", va="bottom",
                        color=TINTA, zorder=5)
        t.set_path_effects(halo)
    ax.text(float(np.mean(x)), 62, "otros choques", ha="center",
            va="center", color=TINTA)
    ax.annotate(nombre_choque, xy=(x[flecha_k], cuota[flecha_k] / 2),
                xycoords="data", xytext=nombre_xy, textcoords="data",
                color=NOTA, ha="center", va="center", arrowprops=FLECHA,
                zorder=6)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)


def _cargar_a1_resumen() -> dict:
    ruta = DATA / "a1_hechos_estilizados.json"
    if not ruta.exists():
        from scripts.hechos_estilizados_a1 import main as _gen_a1
        _gen_a1()
    return json.loads(ruta.read_text(encoding="utf-8"))


# ranura: ancha  usos: Slides01mav.tex (convergencia incondicional vs condicional)
def fig_a1_convergencia(refresh: bool = False) -> None:
    """A1-CONV. Crecimiento per cápita 1970–2019: incondicional vs condicional."""
    d = _cargar_a1_resumen()["convergencia"]["1970_2019"]
    pts = pd.DataFrame(d["points"]).set_index("code")
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: incondicional
    x1 = pts["ln_ypc0_ppp"].to_numpy()
    y1 = pts["g_ypc_pct"].to_numpy()
    ax1.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax1.scatter(x1, y1, s=13, color=NOTA, alpha=0.48, edgecolors="none", zorder=2)
    dest_a = [
        ("KOR", (4, 3)), ("CHN", (4, 1)), ("IRL", (4, 2)),
        ("DEU", (-5, 5)), ("USA", (5, 3)), ("MEX", (4, -6)),
        ("ARG", (-5, -5)), ("ZAF", (-4, -8)),
    ]
    for cc, (dx, dy) in dest_a:
        if cc in pts.index:
            rx, ry = float(pts.loc[cc, "ln_ypc0_ppp"]), float(pts.loc[cc, "g_ypc_pct"])
            ax1.scatter([rx], [ry], s=22, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax1.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=6.2, color=TINTA, zorder=5).set_path_effects(halo)
    xg1 = np.linspace(x1.min() - 0.1, x1.max() + 0.1, 60)
    bu = d["uncond"]
    ax1.plot(xg1, bu["alpha"] + bu["beta"] * xg1, **{**S2, "linewidth": 1.35}, zorder=3)
    ax1.annotate(
        menos(f"β = {bu['beta']:+.2f} (R² = {bu['r2']:.2f})"),
        xy=(0.96, 0.95), xycoords="axes fraction", ha="right", va="top",
        fontsize=6.2, color=TEXTO,
    ).set_path_effects(halo)
    ax1.set_xlim(x1.min() - 0.35, x1.max() + 0.45)
    ax1.set_ylim(-2.6, 7.8)
    ax1.set_xlabel("ln PIB/hab. inicial PPA, 1970")
    ax1.set_ylabel("Crec. geométrico anual, %")
    ax1.set_title("A. Incondicional, 129 países")

    # Panel B: condicional (residuos FWL controlando I/Y, capital humano y población)
    x2 = pts["fwl_x"].to_numpy()
    y2 = pts["fwl_y"].to_numpy()
    ax2.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax2.axvline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax2.scatter(x2, y2, s=13, color=NOTA, alpha=0.48, edgecolors="none", zorder=2)
    dest_b = [
        ("KOR", (4, 3)), ("CHN", (4, 1)), ("IRL", (4, 3)),
        ("USA", (4, 3)), ("MEX", (4, -6)), ("ARG", (-4, -5)), ("VEN", (-4, -5)),
    ]
    for cc, (dx, dy) in dest_b:
        if cc in pts.index:
            rx, ry = float(pts.loc[cc, "fwl_x"]), float(pts.loc[cc, "fwl_y"])
            ax2.scatter([rx], [ry], s=22, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax2.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=6.2, color=TINTA, zorder=5).set_path_effects(halo)
    xg2 = np.linspace(x2.min() - 0.1, x2.max() + 0.1, 60)
    bc = d["cond"]
    ax2.plot(xg2, bc["beta_y0"] * xg2, **{**S1, "linewidth": 1.5}, zorder=3)
    ax2.annotate(
        menos(f"β cond. = {bc['beta_y0']:+.2f} (R² = {bc['r2']:.2f})"),
        xy=(0.96, 0.95), xycoords="axes fraction", ha="right", va="top",
        fontsize=6.2, color=TINTA,
    ).set_path_effects(halo)
    ax2.set_xlim(x2.min() - 0.35, x2.max() + 0.45)
    ax2.set_ylim(-4.6, 5.4)
    ax2.set_xlabel("ln PIB/hab. inicial residualizado")
    ax2.set_ylabel("Crecimiento residualizado, %")
    ax2.set_title("B. Condicional: I/Y, cap. hum. y n")

    guardar(fig, "fig_a1_convergencia.pdf")


# ranura: ancha  usos: Slides01mav.tex (Kaldor C*/Y* nivel medio y crecimiento geométrico)
def fig_a1_kaldor_cy_crecimiento(refresh: bool = False) -> None:
    """A1-KCY. Razón C*/Y* promedio y su crecimiento geométrico anual con ajuste de duraderos."""
    dk = _cargar_a1_resumen()["kaldor_cy"]
    df = pd.DataFrame(dk["countries"]).set_index("code")
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: nivel medio de C*/Y* vs crecimiento geométrico anual en los 47 países
    x = df["cy_star_mean"].to_numpy()
    y = df["g_cy_star_pct"].to_numpy()
    ax1.axhline(0.0, color=SPINE, lw=0.9, ls="--", zorder=1)
    ax1.scatter(x, y, s=15, color=NOTA, alpha=0.52, edgecolors="none", zorder=2)
    etqs = [
        ("USA", (4, 3)), ("GBR", (5, -4)), ("FRA", (-4, 6)),
        ("DEU", (-4, -6)), ("ESP", (5, -6)), ("MEX", (4, -5)),
        ("KOR", (-4, -6)), ("JPN", (4, 4)), ("CHL", (4, 5)), ("COL", (-4, 5)),
    ]
    for cc, (dx, dy) in etqs:
        if cc in df.index:
            rx, ry = float(df.loc[cc, "cy_star_mean"]), float(df.loc[cc, "g_cy_star_pct"])
            ax1.scatter([rx], [ry], s=24, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax1.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=6.2, color=TINTA, zorder=5).set_path_effects(halo)
    ax1.annotate("SCB: crec. = 0", xy=(31.0, 0.04), ha="left", va="bottom",
                 fontsize=6.1, color=NOTA).set_path_effects(halo)
    ax1.set_xlim(28.0, 77.0)
    ax1.set_ylim(-1.55, 1.15)
    ax1.set_xlabel("Promedio muestral de C*/Y*, %")
    ax1.set_ylabel("Crec. geométrico de C*/Y*, % anual")
    ax1.set_title("A. Nivel medio y deriva, 47 países")

    # Panel B: efecto del ajuste de duraderos en C/Y (publicada vs C*/Y*) en 8 economías
    foco = [c for c in ["MEX", "USA", "GBR", "CHL", "ESP", "DEU", "JPN", "KOR"] if c in df.index]
    ypos = np.arange(len(foco))[::-1]
    c_pub = [float(df.loc[c, "cy_pub_mean"]) for c in foco]
    c_str = [float(df.loc[c, "cy_star_mean"]) for c in foco]
    for yi, vp, vs in zip(ypos, c_pub, c_str):
        ax2.plot([vs, vp], [yi, yi], color=SPINE, lw=1.1, zorder=2)
    ax2.scatter(c_pub, ypos, s=24, facecolors=FONDO, edgecolors=TEXTO, lw=1.1, zorder=3)
    ax2.scatter(c_str, ypos, s=26, color=TINTA, zorder=4)
    for yi, vs, vp in zip(ypos, c_str, c_pub):
        ax2.text(vs - 0.9, yi, f"{vs:.1f}", ha="right", va="center", fontsize=6.1, color=TINTA)
    ax2.annotate("C*/Y* ajustada", xy=(c_str[0], ypos[0]), xytext=(-6, 8),
                 textcoords="offset points", ha="right", va="bottom",
                 fontsize=6.2, color=TINTA).set_path_effects(halo)
    ax2.annotate("Ch/Y publicada", xy=(c_pub[0], ypos[0]), xytext=(2, 8),
                 textcoords="offset points", ha="left", va="bottom",
                 fontsize=6.2, color=TEXTO).set_path_effects(halo)
    ax2.set_yticks(ypos, foco, fontsize=6.4)
    ax2.set_xlim(42.0, 75.5)
    ax2.set_ylim(-0.6, len(foco) - 0.1)
    ax2.set_xlabel("Participación del consumo, %")
    ax2.set_title("B. Efecto de reclasificar duraderos")
    ax2.grid(axis="y", visible=False)

    guardar(fig, "fig_a1_kaldor_cy_crecimiento.pdf")


# ranura: ancha  usos: Slides01mav.tex (cambio acumulado P_eq/P_C* y corrección cambiaria)
def fig_a1_precios_equipo_fx(refresh: bool = False) -> None:
    """A1-EQFX. Cambio acumulado de P_eq/P_C* en 45 economías y purga del tipo de cambio."""
    dp = _cargar_a1_resumen()["precios_equipo_fx"]
    df = pd.DataFrame(dp["countries"]).set_index("code").sort_values("cum_log_clean")
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: curva ordenada de los 45 países (puntos log acumulados: crudo vs limpio de FX)
    idx_n = np.arange(len(df))
    y_raw = np.clip(df["cum_log_raw"].to_numpy(), -138.0, 52.0)
    y_cln = np.clip(df["cum_log_clean"].to_numpy(), -138.0, 52.0)
    ax1.axhline(0.0, color=SPINE, lw=0.9, ls="-", zorder=1)
    ax1.axhline(float(dp["median_cum_log_struct"]), color=NOTA, lw=0.85, ls=":", zorder=1)
    ax1.scatter(idx_n, y_raw, s=12, facecolors=FONDO,
                edgecolors=NOTA, lw=0.8, zorder=2)
    ax1.plot(idx_n, y_cln, **{**S1, "linewidth": 1.4}, zorder=3)
    ax1.scatter(idx_n, y_cln, s=13, color=TINTA, zorder=4)
    ax1.annotate("Construcción, mediana +7,6", xy=(1.5, float(dp["median_cum_log_struct"]) + 3.5),
                 ha="left", va="bottom", fontsize=6.0, color=NOTA).set_path_effects(halo)
    ax1.annotate("Equipo sin FX\n43 de 45 < 0", xy=(14, float(y_cln[14])),
                 xytext=(19, -98), ha="left", va="center", fontsize=6.1, color=TINTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.annotate("Crudo con FX", xy=(36, float(y_raw[36])),
                 xytext=(23, 28), ha="center", va="bottom", fontsize=6.0, color=NOTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.set_xlim(-1.5, len(df) + 1.0)
    ax1.set_ylim(-144, 58)
    ax1.set_xticks([0, 15, 30, 44], ["1", "16", "31", "45"])
    ax1.set_xlabel("Economías ordenadas, 1995–2019")
    ax1.set_ylabel("Cambio log acumulado, puntos")
    ax1.set_title("A. Caída secular, 45 economías")

    # Panel B: comparación directa crudo vs limpio de contaminación cambiaria en países testigo
    foco = [c for c in ["CHL", "MEX", "KOR", "GBR", "DEU", "ESP", "USA", "TUR"] if c in df.index]
    ypos = np.arange(len(foco))[::-1]
    raw_v = [float(df.loc[c, "cum_log_raw"]) for c in foco]
    cln_v = [float(df.loc[c, "cum_log_clean"]) for c in foco]
    ax2.axvline(0.0, color=SPINE, lw=0.9, ls="-", zorder=1)
    for yi, vr, vc in zip(ypos, raw_v, cln_v):
        ax2.plot([vc, vr], [yi, yi], color=SPINE, lw=1.15, zorder=2)
    ax2.scatter(raw_v, ypos, s=25, facecolors=FONDO, edgecolors=NOTA, lw=1.1, zorder=3)
    ax2.scatter(cln_v, ypos, s=27, color=TINTA, zorder=4)
    for yi, vc, vr in zip(ypos, cln_v, raw_v):
        ax2.text(min(vc, vr) - 4.2, yi, menos(f"{vc:+.0f}"), ha="right", va="center",
                 fontsize=6.1, color=TINTA)
    ax2.annotate("● Sin FX", xy=(cln_v[0], ypos[0]), xytext=(0, 7),
                 textcoords="offset points", ha="center", va="bottom",
                 fontsize=6.0, color=TINTA).set_path_effects(halo)
    ax2.annotate("○ Crudo", xy=(raw_v[0], ypos[0]), xytext=(4, 7),
                 textcoords="offset points", ha="left", va="bottom",
                 fontsize=6.0, color=NOTA).set_path_effects(halo)
    ax2.set_yticks(ypos, foco, fontsize=6.4)
    ax2.set_xlim(-134, 26)
    ax2.set_ylim(-0.65, len(foco) + 0.35)
    ax2.set_xlabel("Δ log(P_eq / P_C*), puntos log")
    ax2.set_title("B. Purga del tipo de cambio")
    ax2.grid(axis="y", visible=False)

    guardar(fig, "fig_a1_precios_equipo_fx.pdf")


# ranura: ancha  usos: Slides01mav.tex (políticas públicas y deuda)
def fig_a1_fisco_largo_plazo(refresh: bool = False) -> None:
    """A1-FISC. Absorción e impuestos indirectos del gobierno y deuda pública BIS."""
    df_all = _cargar_a1_resumen()["fisco_y_deuda"]
    tab = pd.DataFrame(df_all["table_countries"]).set_index("code")
    traj = df_all["debt_trajectories"]
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: consumo público + inversión pública e impuestos indirectos (% PIB, 2015-2019)
    foco = [c for c in ["FRA", "JPN", "DEU", "BRA", "GBR", "ESP", "KOR", "USA", "MEX"] if c in tab.index]
    ypos = np.arange(len(foco))[::-1]
    cg = np.array([float(tab.loc[c, "cg_gdp"]) for c in foco])
    ig = np.array([float(tab.loc[c, "ig_gdp"]) for c in foco])
    tx = np.array([float(tab.loc[c, "tax_ind_gdp"]) for c in foco])
    ax1.barh(ypos, cg, height=0.56, color=BARRA_COLORES[1], edgecolor=TINTA, lw=0.55, zorder=2)
    ax1.barh(ypos, ig, left=cg, height=0.56, color=BARRA_COLORES[0], edgecolor=TINTA, lw=0.55, zorder=3)
    ax1.scatter(tx, ypos, marker="d", s=22, color=FONDO, edgecolors=TINTA, lw=1.1, zorder=5)
    for yi, tot in zip(ypos, cg + ig):
        ax1.text(tot + 0.5, yi, f"{tot:.1f}", ha="left", va="center", fontsize=6.1, color=TINTA)
    ax1.annotate("Cg + Ig", xy=(cg[0] + ig[0] / 2, ypos[0]), xytext=(0, 8),
                 textcoords="offset points", ha="center", va="bottom", fontsize=6.1, color=TINTA)
    ax1.annotate("Imp. ind. ◇", xy=(tx[0], ypos[0]), xytext=(-4, 8),
                 textcoords="offset points", ha="right", va="bottom", fontsize=6.1, color=TEXTO)
    ax1.set_yticks(ypos, foco, fontsize=6.4)
    ax1.set_xlim(0.0, 33.5)
    ax1.set_ylim(-0.6, len(foco) + 0.2)
    ax1.set_xlabel("% del PIB, media 2015–2019")
    ax1.set_title("A. Gasto e imp. indirectos")
    ax1.grid(axis="y", visible=False)

    # Panel B: trayectorias seculares de deuda pública BIS (% del PIB)
    series_d = [
        ("JPN", {**S2, "linewidth": 1.25}, TEXTO),
        ("USA", {**S1, "linewidth": 1.50}, TINTA),
        ("GBR", {**S3, "linewidth": 1.20}, TEXTO),
        ("DEU", {**S4, "linewidth": 1.25}, NOTA),
        ("MEX", {**S1, "color": NOTA, "linewidth": 1.25}, TINTA),
    ]
    curvas = []
    for cc, est, c_txt in series_d:
        if cc not in traj:
            continue
        dts = pd.to_datetime(traj[cc]["date"])
        vals = np.asarray(traj[cc]["value"], dtype=float)
        mask = dts >= pd.Timestamp("1980-01-01")
        dts, vals = dts[mask], vals[mask]
        xf = (dts.year + (dts.month - 0.5) / 12.0).to_numpy()
        ax2.plot(xf, vals, **est, zorder=3)
        curvas.append((xf, vals, f"{cc} {vals[-1]:.0f}", c_txt))
    for yr, lbl in [(2009.0, "CFG"), (2020.3, "COVID")]:
        ax2.axvline(yr, color=REJILLA, lw=0.9, ls="--", zorder=1)
        ax2.text(yr, 222, lbl, ha="center", va="top", fontsize=5.9, color=NOTA).set_path_effects(halo)
    ax2.set_xlim(1980, 2034.5)
    ax2.set_ylim(10, 230)
    ax2.set_xticks([1985, 2000, 2015, 2025])
    ax2.set_xlabel("Año")
    ax2.set_ylabel("Deuda pública, % del PIB")
    ax2.set_title("B. Escalones de deuda pública")
    _etiquetar_finales_float(ax2, curvas)

    guardar(fig, "fig_a1_fisco_largo_plazo.pdf")


# ranura: ancha  usos: Slides01mav.tex (mercado laboral anual: horas y empleo)
def fig_a1_trabajo_anual(refresh: bool = False) -> None:
    """A1-LABY. Horas anuales por ocupado frente al desarrollo y trayectorias seculares."""
    dl = _cargar_a1_resumen()["trabajo_anual"]
    cross = pd.DataFrame(dl["cross_2019"]).set_index("code")
    traj = dl["trajectories"]
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: corte transversal 2019 (CN en primer plano, resto PWT tenue)
    cn = cross[cross["avh_source"] == "CN"]
    ot = cross[cross["avh_source"] != "CN"]
    ax1.scatter(ot["ln_ypc_ppp"], ot["avh"], s=11, color=REJILLA, edgecolors=NOTA, lw=0.4, zorder=1)
    ax1.scatter(cn["ln_ypc_ppp"], cn["avh"], s=18, color=TEXTO, alpha=0.78, zorder=3)
    xg = np.linspace(float(cn["ln_ypc_ppp"].min()) - 0.1, float(cn["ln_ypc_ppp"].max()) + 0.1, 50)
    ax1.plot(xg, dl["intercept_cn"] + dl["slope_cn"] * xg, **{**S1, "linewidth": 1.4}, zorder=2)
    for cc, (dx, dy) in [
        ("COL", (-5, 4)), ("MEX", (4, 3)), ("KOR", (4, 3)),
        ("USA", (4, 3)), ("ESP", (-5, -4)), ("GBR", (-5, 4)),
        ("FRA", (-5, -4)), ("DEU", (-5, -3)),
    ]:
        if cc in cross.index:
            rx, ry = float(cross.loc[cc, "ln_ypc_ppp"]), float(cross.loc[cc, "avh"])
            ax1.scatter([rx], [ry], s=25, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax1.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=6.2, color=TINTA, zorder=5).set_path_effects(halo)
    ax1.annotate(
        menos(f"CN: {dl['slope_cn']:+.0f} h/pt log (R² = {dl['r2_cn']:.2f})"),
        xy=(0.03, 0.03), xycoords="axes fraction", ha="left", va="bottom",
        fontsize=6.0, color=TINTA,
    ).set_path_effects(halo)
    ax1.set_xlim(6.6, 12.1)
    ax1.set_ylim(1150, 2640)
    ax1.set_xlabel("ln PIB/hab. en PPA, 2019")
    ax1.set_ylabel("Horas anuales por ocupado")
    ax1.set_title("A. Corte transversal, 2019")

    # Panel B: trayectorias 1970-2024
    lineas = [
        ("MEX", {**S1, "linewidth": 1.50}, TINTA),
        ("KOR", {**S2, "linewidth": 1.35}, TEXTO),
        ("USA", {**S3, "linewidth": 1.35}, TINTA),
        ("ESP", {**S4, "linewidth": 1.25}, TEXTO),
        ("FRA", {**S2, "color": NOTA, "linewidth": 1.15}, NOTA),
        ("DEU", {**S1, "color": NOTA, "linewidth": 1.25}, NOTA),
    ]
    curvas = []
    for cc, est, c_txt in lineas:
        if cc not in traj or not traj[cc]["year_avh"]:
            continue
        xa = np.asarray(traj[cc]["year_avh"], dtype=float)
        ya = np.asarray(traj[cc]["avh"], dtype=float)
        ax2.plot(xa, ya, **est, zorder=3)
        curvas.append((xa, ya, f"{cc} {ya[-1]:.0f}", c_txt))
    ax2.set_xlim(1970, 2035.5)
    ax2.set_ylim(1240, 2980)
    ax2.set_xticks([1975, 1990, 2005, 2020])
    ax2.set_xlabel("Año")
    ax2.set_ylabel("Horas anuales por ocupado")
    ax2.set_title("B. Evolución secular, 1970–2024")
    _etiquetar_finales_float(ax2, curvas)

    guardar(fig, "fig_a1_trabajo_anual.pdf")


# ranura: ancha  usos: Slides01mav.tex (volatilidad consumo duraderos vs modelos RBC)
def fig_a1_consumo_duraderos_rbc(refresh: bool = False) -> None:
    """A1-CRBC. Volatilidad relativa del consumo en 3 definiciones frente a modelos RBC."""
    dc = _cargar_a1_resumen()["consumo_duraderos_rbc"]
    df = pd.DataFrame(dc["countries"]).set_index("code")
    rbc = dc["rbc_benchmarks"]
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Bandas verticales de referencia de modelos RBC en Panel A
    v_div = float(rbc["rbc_canonico_div"]["hp"])
    v_lot = float(rbc["rbc_indivisible"]["hp"])
    v_mul = float(rbc["rbc_multichoque"]["hp"])
    v_soe = float(rbc["soe_ag_tendencia"]["hp"])

    ax1.axvspan(v_lot, v_div, color=REJILLA, alpha=0.85, zorder=1)
    ax1.axvline(v_mul, color=NOTA, lw=1.0, ls="--", zorder=1)
    ax1.axvline(1.0, color=SPINE, lw=0.9, ls=":", zorder=1)
    ax1.axvline(v_soe, color=TEXTO, lw=1.0, ls="-.", zorder=1)

    foco = [c for c in ["KOR", "CHL", "ESP", "MEX", "GBR", "FRA", "USA", "JPN", "DEU"] if c in df.index]
    ypos = np.arange(len(foco))[::-1]
    v_tot = [float(df.loc[c, "sc_tot_hp"]) for c in foco]
    v_nds = [float(df.loc[c, "sc_nds_hp"]) for c in foco]
    v_str = [float(df.loc[c, "sc_star_hp"]) for c in foco]

    for yi, vt, vs in zip(ypos, v_tot, v_str):
        ax1.plot([vs, vt], [yi, yi], color=SPINE, lw=1.1, ls="-", zorder=2)
    ax1.scatter(v_tot, ypos, marker="s", s=22, facecolors=FONDO, edgecolors=NOTA, lw=1.0, zorder=3)
    ax1.scatter(v_nds, ypos, marker="o", s=22, facecolors=REJILLA, edgecolors=TEXTO, lw=0.9, zorder=4)
    ax1.scatter(v_str, ypos, marker="o", s=26, color=TINTA, zorder=5)

    y_top = len(foco) - 0.15
    ax1.text((v_lot + v_div) / 2, y_top, "RBC", ha="center", va="bottom", fontsize=5.9, color=TEXTO)
    ax1.text(v_mul, y_top, "Multi", ha="center", va="bottom", fontsize=5.9, color=NOTA)
    ax1.text(v_soe, y_top, "SOE", ha="center", va="bottom", fontsize=5.9, color=TEXTO)
    ax1.text(1.62, -0.45, "● C*   ○ CND+S   □ Ch", ha="right", va="center",
             fontsize=5.8, color=TEXTO).set_path_effects(halo)

    ax1.set_yticks(ypos, foco, fontsize=6.4)
    ax1.set_xlim(0.22, 1.66)
    ax1.set_ylim(-0.75, len(foco) + 0.55)
    ax1.set_xlabel("σ(c) / σ(y), ciclo HP")
    ax1.set_title("A. Tres medidas frente al RBC")
    ax1.grid(axis="y", visible=False)

    # Panel B: escalera en las 41 economías
    etapas = np.array([0.0, 1.0, 2.0])
    mat = np.clip(df[["sc_tot_hp", "sc_nds_hp", "sc_star_hp"]].to_numpy(), 0.2, 1.72)
    for fila in mat:
        ax2.plot(etapas, fila, color=REJILLA, lw=0.65, ls="-", zorder=1)
    meds = np.median(df[["sc_tot_hp", "sc_nds_hp", "sc_star_hp"]].to_numpy(), axis=0)
    p25 = np.percentile(df[["sc_tot_hp", "sc_nds_hp", "sc_star_hp"]].to_numpy(), 25, axis=0)
    p75 = np.percentile(df[["sc_tot_hp", "sc_nds_hp", "sc_star_hp"]].to_numpy(), 75, axis=0)
    ax2.fill_between(etapas, p25, p75, color=BARRA_COLORES[2], alpha=0.35, zorder=2)
    ax2.plot(etapas, meds, **{**S1, "linewidth": 1.8}, zorder=4)
    ax2.scatter(etapas, meds, s=30, color=TINTA, zorder=5)
    for xi, mv in zip(etapas, meds):
        ax2.annotate(f"{mv:.2f}", xy=(xi, float(mv)), xytext=(0, 6),
                     textcoords="offset points", ha="center", va="bottom",
                     fontsize=6.3, color=TINTA, zorder=6).set_path_effects(halo)
    ax2.axhline(1.0, color=SPINE, lw=0.85, ls=":", zorder=2)
    ax2.axhline(v_mul, color=NOTA, lw=0.9, ls="--", zorder=2)
    ax2.axhline(v_div, color=TEXTO, lw=0.9, ls="-.", zorder=2)
    ax2.text(2.04, v_mul + 0.02, "RBC multichoque 0,50", ha="right", va="bottom", fontsize=5.9, color=NOTA)
    ax2.text(2.04, v_div - 0.03, "RBC base 0,35", ha="right", va="top", fontsize=5.9, color=TEXTO)
    ax2.set_xticks(etapas, ["Total\nCh", "Sin dur.\nCND+S", "Imputado\nC*"], fontsize=6.2)
    ax2.set_xlim(-0.22, 2.22)
    ax2.set_ylim(0.20, 1.78)
    ax2.set_ylabel("σ(c) / σ(y), 41 economías")
    ax2.set_title("B. Mediana y rango intercuartil")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_a1_consumo_duraderos_rbc.pdf")


# ranura: ancha  usos: Slides01mav.tex (inflación, tasas y diferencial financiero en el ciclo)
def fig_a1_monetario_financiero(refresh: bool = False) -> None:
    """A1-MON. Inflación y tasas de política 2001–2026, y diferencial corporativo Baa–10Y."""
    m = pd.read_csv(DATA / "t01_monthly.csv.gz", parse_dates=["date"])
    rates = pd.read_csv(DATA / "t01_blocks" / "m_rates.csv.gz", parse_dates=["date"])
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: inflación anual del IPC en EUA y México + tasa de política de EUA (2001-2026)
    for cc, est, lbl, xy_lbl in [
        ("MEX", {**S2, "linewidth": 1.25}, "IPC MEX", (2015.5, 6.7)),
        ("USA", {**S1, "linewidth": 1.45}, "IPC EUA", (2022.4, 9.3)),
    ]:
        piv = (
            m[(m["code"] == cc) & (m["variable"].isin(["cpi", "policy_rate"]))]
            .pivot_table(index="date", columns="variable", values="value")
            .sort_index()
        )
        inf = (100.0 * (piv["cpi"] / piv["cpi"].shift(12) - 1.0)).loc["2001-01-01":].dropna()
        xf = (inf.index.year + (inf.index.month - 0.5) / 12.0).to_numpy()
        ax1.plot(xf, inf.to_numpy(), **est, zorder=3)
        ax1.text(xy_lbl[0], xy_lbl[1], lbl, fontsize=6.2,
                 color=TINTA if cc == "USA" else TEXTO).set_path_effects(halo)

    pr_us = (
        m[(m["code"] == "USA") & (m["variable"] == "policy_rate")]
        .set_index("date")["value"].sort_index().loc["2001-01-01":].dropna()
    )
    xf_pr = (pr_us.index.year + (pr_us.index.month - 0.5) / 12.0).to_numpy()
    ax1.plot(xf_pr, pr_us.to_numpy(), **{**S4, "linewidth": 1.35}, zorder=2)
    ax1.text(2005.6, 5.55, "Fed Funds", fontsize=6.1, color=NOTA).set_path_effects(halo)
    ax1.axhline(2.0, color=REJILLA, lw=0.8, ls="--", zorder=1)
    ax1.axhline(0.0, color=SPINE, lw=0.7, zorder=1)
    ax1.set_xlim(2001.0, 2026.8)
    ax1.set_ylim(-2.2, 10.6)
    ax1.set_xticks([2005, 2012, 2019, 2025])
    ax1.set_xlabel("Año")
    ax1.set_ylabel("% anual")
    ax1.set_title("A. Inflación y tasa de política")

    # Panel B: diferencial corporativo Baa - bono del Tesoro a 10 años en EUA con recesiones NBER
    us_r = (
        rates[rates["code"] == "USA"]
        .pivot_table(index="date", columns="variable", values="value")
        .sort_index()
    )
    sp = (us_r["yield_corp_baa"] - us_r["yield_10y"]).loc["1975-01-01":].dropna()
    sombrear_recesiones(ax2, desde=sp.index[0], refresh=refresh)
    ax2.plot(sp.index, sp.to_numpy(), **{**S1, "linewidth": 1.25}, zorder=3)
    ax2.axhline(float(sp.mean()), color=NOTA, lw=0.85, ls=":", zorder=2)
    p09 = sp.loc["2008-01-01":"2009-12-31"].idxmax()
    ax2.annotate(f"CFG: {sp.loc[p09]:.1f} pp", xy=(p09, float(sp.loc[p09])),
                 xytext=(pd.Timestamp("2018-06-01"), 5.75), ha="center", va="center",
                 fontsize=6.1, color=TINTA, arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax2.annotate("sombras: recesiones NBER\ncrédito procíclico: 36/38",
                 xy=(0.03, 0.95), xycoords="axes fraction", ha="left", va="top",
                 fontsize=6.0, color=NOTA).set_path_effects(halo)
    ax2.set_xlim(sp.index[0], sp.index[-1] + pd.Timedelta(days=180))
    ax2.set_ylim(0.6, 6.45)
    ax2.set_ylabel("Prima Baa − Tesoro 10A, pp")
    ax2.set_title("B. Prima corporativa, EUA")

    guardar(fig, "fig_a1_monetario_financiero.pdf")


# ---------------------------------------------------------------------------
# Tanda 15: rediseño Mazo 2 (Slides2: fases+TVC, 2 capitales, KORV KLEMS, intangibles, EGM)
# ---------------------------------------------------------------------------
_CACHE_A2: dict | None = None


def _cargar_a2_resumen() -> dict:
    """Carga (o genera offline si falta) el resumen numérico de Mazo 2."""
    global _CACHE_A2
    if _CACHE_A2 is not None:
        return _CACHE_A2
    ruta_j = DATA / "a2_modelos_crecimiento.json"
    if not ruta_j.exists():
        from scripts.modelos_crecimiento_a2 import ejecutar_todo as _ejecutar_a2
        _CACHE_A2 = _ejecutar_a2()
    else:
        _CACHE_A2 = json.loads(ruta_j.read_text(encoding="utf-8"))
    return _CACHE_A2


# ranura: ancha  usos: Slides02mav.tex (sendas divergentes y condición de transversalidad)
def fig_a2_diagrama_fases_tvc(refresh: bool = False) -> None:
    """A2-TVC. Selección de la senda de silla frente a trayectorias divergentes (factibilidad y TVC)."""
    d = _cargar_a2_resumen()["diagrama_fases"]
    kstar = float(d["ss"]["k"])
    cstar = float(d["ss"]["c"])
    kk = np.asarray(d["k_grid"], dtype=float)
    c_dk0 = np.asarray(d["c_dk0"], dtype=float)
    c_dc0 = np.asarray([np.nan if v is None else float(v) for v in d["c_dc0"]], dtype=float)
    sk = np.asarray(d["saddle_k"], dtype=float)
    sc = np.asarray(d["saddle_c"], dtype=float)
    up_k = np.asarray(d["div_up"]["k"], dtype=float)
    up_c = np.asarray(d["div_up"]["c"], dtype=float)
    dn_k = np.asarray(d["div_dn"]["k"], dtype=float)
    dn_c = np.asarray(d["div_dn"]["c"], dtype=float)
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: tres trayectorias desde k_0 = 1,6 en el plano de fases
    ax1.plot(kk, c_dk0, **{**S4, "linewidth": 1.05}, zorder=2)
    m_dc = np.isfinite(c_dc0) & (c_dc0 >= 0.05) & (c_dc0 <= 1.30)
    ax1.plot(kk[m_dc], c_dc0[m_dc], **{**S3, "linewidth": 1.05}, zorder=2)
    ax1.plot(sk, sc, **{**S1, "linewidth": 1.65}, zorder=4)
    ax1.plot(up_k, up_c, **{**S2, "color": TEXTO, "linewidth": 1.3}, marker="o", ms=2.2, zorder=5)
    ax1.plot(dn_k, dn_c, **{**S2, "color": NOTA, "linewidth": 1.3}, marker="s", ms=2.0, zorder=5)
    ax1.scatter([kstar], [cstar], s=28, facecolors=FONDO, edgecolors=TINTA, lw=1.3, zorder=6)
    ax1.axvline(1.6, color=REJILLA, lw=0.8, ls=":", zorder=1)

    iu = min(4, len(up_k) - 1)
    idn = min(8, len(dn_k) - 1)
    ax1.annotate("Consumo alto:\nagota k en T finito", xy=(float(up_k[iu]), float(up_c[iu])),
                 xytext=(0.65, 1.15), ha="left", va="top", fontsize=5.9, color=TEXTO,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.annotate("Senda de silla:\nconverge a e.e.", xy=(2.55, float(np.interp(2.55, sk, sc))),
                 xytext=(2.45, 0.90), ha="center", va="bottom", fontsize=5.9, color=TINTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.annotate("Consumo bajo:\nviola TVC (c → 0)", xy=(float(dn_k[idn]), float(dn_c[idn])),
                 xytext=(2.55, 0.16), ha="left", va="bottom", fontsize=5.9, color=NOTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.set_xlim(0.45, 5.8)
    ax1.set_ylim(0.05, 1.32)
    ax1.set_xlabel("Capital heredado  k")
    ax1.set_ylabel("Consumo  c")
    ax1.set_title("A. Tres elecciones desde k₀ = 1,6")

    # Panel B: evolución temporal del capital k_t en las tres sendas
    # Reconstruir senda convergente desde k0 = 1.6 usando interpolación sobre la senda de silla
    k_opt = [1.6]
    alpha, delta, gamma = float(d["params"]["alpha"]), float(d["params"]["delta"]), float(d["params"]["gamma"])
    from scipy.optimize import brentq
    for _ in range(28):
        kv = k_opt[-1]
        cv = float(np.interp(kv, sk, sc))
        lv = float(brentq(lambda l: gamma * cv * (l ** alpha) - (1.0 - alpha) * (kv ** alpha) * (1.0 - l), 1e-8, 1.0 - 1e-8))
        yv = (kv ** alpha) * (lv ** (1.0 - alpha))
        k_opt.append(float(yv + (1.0 - delta) * kv - cv))
    t_opt = np.arange(len(k_opt))
    t_up = np.arange(len(up_k))
    t_dn = np.arange(len(dn_k))

    ax2.axhline(kstar, color=SPINE, lw=0.9, ls=":", zorder=1)
    ax2.plot(t_opt, k_opt, **{**S1, "linewidth": 1.65}, zorder=4)
    ax2.plot(t_up, up_k, **{**S2, "color": TEXTO, "linewidth": 1.3}, zorder=3)
    m_dn_b = dn_k <= 5.65
    ax2.plot(t_dn[m_dn_b], dn_k[m_dn_b], **{**S3, "color": NOTA, "linewidth": 1.3}, zorder=3)
    ax2.text(27.5, kstar - 0.14, f"k* = {kstar:.2f}", ha="right", va="top", fontsize=6.0, color=TINTA).set_path_effects(halo)
    ax2.text(len(up_k) - 0.3, max(up_k[-1], 0.25) + 0.12, "k → 0 (infactible)", ha="left", va="bottom", fontsize=5.9, color=TEXTO).set_path_effects(halo)
    ax2.annotate("Sobreacumulación\n(viola TVC)", xy=(12.0, float(np.interp(12.0, t_dn, dn_k))),
                 xytext=(3.2, 4.75), ha="left", va="center", fontsize=5.9, color=NOTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax2.set_xlim(0, 28)
    ax2.set_ylim(0.0, 5.7)
    ax2.set_xlabel("Periodos  $t$")
    ax2.set_ylabel("Acervo de capital  $k_t$")
    ax2.set_title("B. Trayectorias temporales de $k_t$")

    guardar(fig, "fig_a2_diagrama_fases_tvc.pdf")


# ranura: ancha  usos: Slides02mav.tex (convergencia e IRFs con estructuras y equipo: ΔA vs ΔQ)
def fig_a2_dos_capitales_irf(refresh: bool = False) -> None:
    """A2-2CAP. Transición permanente e IRFs locales con estructuras K_s y equipo K_e (ΔA vs ΔQ)."""
    tr = _cargar_a2_resumen()["transiciones_e_irfs"]
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: transición ante mejora permanente ΔQ = +10% frente a ΔA equivalente en PIB de largo plazo
    t_tr = np.arange(36)
    pq = tr["perm_q10"]
    pa = tr["perm_a_eq"]
    ax1.plot(t_tr, pq["ke"][:36], **{**S1, "linewidth": 1.65}, zorder=4)
    ax1.plot(t_tr, pq["y"][:36], **{**S2, "linewidth": 1.35}, zorder=3)
    ax1.plot(t_tr, pq["ks"][:36], **{**S3, "color": NOTA, "linewidth": 1.25}, zorder=3)
    ax1.plot(t_tr, pa["ke"][:36], **{**S4, "color": TEXTO, "linewidth": 1.2}, zorder=2)
    ax1.axhline(0.0, color=SPINE, lw=0.7, zorder=1)

    ax1.text(34.5, pq["ke"][35] - 0.55, f"Ke bajo ΔQ (+{pq['ke'][35]:.1f}%)", ha="right", va="top", fontsize=6.0, color=TINTA).set_path_effects(halo)
    ax1.text(34.5, pq["y"][35] + 0.35, f"Y y Ks bajo ΔQ (+{pq['y'][35]:.1f}%)", ha="right", va="bottom", fontsize=5.9, color=TEXTO).set_path_effects(halo)
    ax1.annotate("En ΔA neutro:\nKe y Ks suben igual", xy=(12, pa["ke"][12]),
                 xytext=(14, 6.6), ha="left", va="center", fontsize=5.8, color=NOTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.set_xlim(0, 35)
    ax1.set_ylim(-0.8, 13.6)
    ax1.set_xlabel("Años desde el cambio permanente")
    ax1.set_ylabel("% respecto a SCB inicial")
    ax1.set_title("A. Transición permanente: ΔQ vs ΔA")

    # Panel B: IRFs locales ante impulsos persistentes del 1% (e_a vs e_q)
    irf_a = tr["irf_a_1pct"]
    irf_q = tr["irf_q_1pct"]
    h = np.arange(26)
    ax2.axhline(0.0, color=SPINE, lw=0.75, zorder=1)
    ax2.plot(h, irf_q["ke"][:26], **{**S1, "linewidth": 1.6}, zorder=4)
    ax2.plot(h, irf_a["y"][:26], **{**S2, "linewidth": 1.35}, zorder=3)
    ax2.plot(h, irf_a["c"][:26], **{**S3, "color": TEXTO, "linewidth": 1.25}, zorder=3)
    ax2.plot(h, irf_q["c"][:26], **{**S4, "color": NOTA, "linewidth": 1.3}, zorder=4)
    ax2.plot(h, irf_q["ks"][:26], **{**S2, "color": NOTA, "linewidth": 1.05}, zorder=2)

    ax2.annotate("Ke ante ΔQ", xy=(3.0, irf_q["ke"][3]), xytext=(6.5, 1.34),
                 ha="left", va="center", fontsize=6.0, color=TINTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax2.annotate("Y ante ΔA", xy=(5.0, irf_a["y"][5]), xytext=(11.5, 1.04),
                 ha="left", va="center", fontsize=5.9, color=TEXTO,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax2.text(8.0, irf_a["c"][8] - 0.06, "C ante ΔA", ha="center", va="top", fontsize=5.9, color=TEXTO).set_path_effects(halo)
    ax2.text(11.5, irf_q["c"][11] + 0.05, "C ante ΔQ (<0 en t=0)", ha="left", va="bottom", fontsize=5.8, color=NOTA).set_path_effects(halo)
    ax2.text(4.5, irf_q["ks"][2] - 0.03, "Ks ante ΔQ (<0)", ha="left", va="top", fontsize=5.8, color=NOTA).set_path_effects(halo)
    ax2.set_xlim(0, 25)
    ax2.set_ylim(-0.46, 1.56)
    ax2.set_xlabel("Horizonte  h  (años)")
    ax2.set_ylabel("Respuesta al impulso, %")
    ax2.set_title("B. IRFs ante choque 1%: ΔA vs ΔQ")

    guardar(fig, "fig_a2_dos_capitales_irf.pdf")


# ranura: ancha  usos: Slides02mav.tex (auge del capital intangible frente al equipo físico)
def fig_a2_intangibles_equipo(refresh: bool = False) -> None:
    """A2-INTAN. Expansión secular del capital intangible (IPP) frente al equipo físico en 54 economías."""
    di = _cargar_a2_resumen()["korv_e_intangibles"]
    df = pd.DataFrame(di["intangibles_countries"]).set_index("code")
    traj = di["intangibles_trajectories"]
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: trayectorias de I_IPP / PIB (1995-2023)
    lineas = [
        ("JPN", {**S2, "linewidth": 1.25}, TEXTO),
        ("KOR", {**S3, "linewidth": 1.30}, TINTA),
        ("USA", {**S1, "linewidth": 1.55}, TINTA),
        ("FRA", {**S4, "linewidth": 1.25}, TEXTO),
        ("DEU", {**S2, "color": NOTA, "linewidth": 1.15}, NOTA),
        ("MEX", {**S1, "color": NOTA, "linewidth": 1.20}, NOTA),
    ]
    curvas = []
    for cc, est, c_txt in lineas:
        if cc not in traj:
            continue
        xa = np.asarray(traj[cc]["year"], dtype=float)
        ya = np.asarray(traj[cc]["iipp_gdp"], dtype=float)
        ax1.plot(xa, ya, **est, zorder=3)
        curvas.append((xa, ya, f"{cc} {ya[-1]:.1f}", c_txt))
    ax1.set_xlim(1995, 2031.5)
    ax1.set_ylim(0.0, 8.0)
    ax1.set_xticks([1995, 2005, 2015, 2023])
    ax1.set_xlabel("Año")
    ax1.set_ylabel("Inversión intangible, % del PIB")
    ax1.set_title("A. Auge secular de IPP, 1995–2023")
    _etiquetar_finales_float(ax1, curvas)

    # Panel B: equipo físico vs intangibles (% del PIB, último año) en 54 economías
    df_sub = df[df["iipp_gdp_1"] < 14.0]  # excluye outlier fiscal IRL (>20%) del rango visual, anotado aparte
    ax2.plot([0, 12.5], [0, 12.5], color=SPINE, lw=0.9, ls="--", zorder=1)
    ax2.scatter(df_sub["ieq_gdp_1"], df_sub["iipp_gdp_1"], s=14, color=NOTA, alpha=0.52, edgecolors="none", zorder=2)
    for cc, (dx, dy) in [
        ("USA", (-5, 4)), ("SWE", (-5, 4)), ("GBR", (-5, 3)),
        ("FRA", (-5, -5)), ("JPN", (4, 3)), ("KOR", (4, 3)),
        ("ESP", (-5, -4)), ("DEU", (5, -4)), ("MEX", (4, 3)),
    ]:
        if cc in df_sub.index:
            rx, ry = float(df_sub.loc[cc, "ieq_gdp_1"]), float(df_sub.loc[cc, "iipp_gdp_1"])
            ax2.scatter([rx], [ry], s=24, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax2.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=6.1, color=TINTA, zorder=5).set_path_effects(halo)
    ax2.text(1.9, 8.6, "Arriba de 45°:\nintangible > equipo", ha="left", va="top",
             fontsize=5.9, color=TINTA).set_path_effects(halo)
    ax2.text(12.2, 0.35, f"Crece en {di['n_ipp_rising']}/{di['n_ipp_total']} países", ha="right", va="bottom",
             fontsize=5.9, color=NOTA).set_path_effects(halo)
    ax2.set_xlim(1.5, 12.6)
    ax2.set_ylim(0.0, 9.2)
    ax2.set_xlabel("Equipo físico / PIB, %")
    ax2.set_ylabel("Inversión intangible / PIB, %")
    ax2.set_title("B. Intangibles vs equipo, 54 países")

    guardar(fig, "fig_a2_intangibles_equipo.pdf")


# ranura: ancha  usos: Slides02mav.tex (evidencia internacional EU-KLEMS de oferta calificada y prima salarial)
def fig_a2_korv_internacional(refresh: bool = False) -> None:
    """A2-KORV. Evidencia internacional en 25 economías (EU-KLEMS): oferta calificada, prima y equipo."""
    dk = _cargar_a2_resumen()["korv_e_intangibles"]
    df = pd.DataFrame(dk["korv_countries"]).set_index("code")
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: crecimiento medio anual de oferta relativa calificada vs cambio medio anual de prima salarial
    x1 = df["ann_ls_lu"].to_numpy()
    y1 = df["ann_ws_wu"].to_numpy()
    ax1.axhline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    # Contrafactual de demanda fija sin profundización de equipo: dlog(w_s/w_u) = -(1/sigma_su)*dlog(L_s/L_u) con sigma_su=1.5
    xg = np.linspace(0.5, 6.6, 50)
    ax1.plot(xg, -(1.0 / 1.5) * xg, **{**S4, "color": NOTA, "linewidth": 1.15}, zorder=2)
    # Recta MCO observada entre países
    b1, a1 = np.polyfit(x1, y1, 1)
    ax1.plot(xg, a1 + b1 * xg, **{**S2, "linewidth": 1.25}, zorder=2)
    ax1.scatter(x1, y1, s=16, color=NOTA, alpha=0.58, edgecolors="none", zorder=3)
    for cc, (dx, dy) in [
        ("DEU", (-4, 5)), ("SWE", (4, 4)), ("DNK", (-5, 4)),
        ("FRA", (4, 3)), ("ESP", (4, -5)), ("GBR", (-5, 4)),
        ("NLD", (-5, -5)), ("ITA", (4, -4)), ("POL", (4, 4)), ("JPN", (-4, -5)),
    ]:
        if cc in df.index:
            rx, ry = float(df.loc[cc, "ann_ls_lu"]), float(df.loc[cc, "ann_ws_wu"])
            ax1.scatter([rx], [ry], s=24, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax1.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=6.0, color=TINTA, zorder=5).set_path_effects(halo)
    ax1.annotate("Sin equipo (σ = 1,5)", xy=(4.8, -3.2), xytext=(2.8, -3.85),
                 ha="center", va="top", fontsize=5.8, color=NOTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.text(0.65, 1.55, "Oferta calificada > 0\nen 25 de 25 países", ha="left", va="top",
             fontsize=5.9, color=TINTA).set_path_effects(halo)
    ax1.set_xlim(0.4, 6.7)
    ax1.set_ylim(-4.35, 1.85)
    ax1.set_xlabel("Crec. oferta calificada Ls/Lu, % anual")
    ax1.set_ylabel("Cambio prima ws/wu, % anual")
    ax1.set_title("A. Oferta y prima, 25 países KLEMS")

    # Panel B: cambio precio relativo del equipo vs profundización de equipo por no calificado
    x2 = df["ann_pk_pc"].to_numpy()
    y2 = df["ann_ke_lu"].to_numpy()
    ax2.axhline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax2.axvline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    xg2 = np.linspace(x2.min() - 0.2, x2.max() + 0.2, 50)
    b2, a2 = np.polyfit(x2, y2, 1)
    ax2.plot(xg2, a2 + b2 * xg2, **{**S1, "linewidth": 1.3}, zorder=2)
    ax2.scatter(x2, y2, s=16, color=NOTA, alpha=0.58, edgecolors="none", zorder=3)
    for cc, (dx, dy) in [
        ("USA", (5, 3)), ("GBR", (4, -5)), ("FRA", (-4, 4)),
        ("DEU", (4, -5)), ("ESP", (4, 4)), ("IRL", (-5, 4)),
        ("POL", (-5, -5)), ("ITA", (-5, 3)), ("GRC", (-5, 4)),
    ]:
        if cc in df.index:
            rx, ry = float(df.loc[cc, "ann_pk_pc"]), float(df.loc[cc, "ann_ke_lu"])
            ax2.scatter([rx], [ry], s=24, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax2.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=6.0, color=TINTA, zorder=5).set_path_effects(halo)
    ax2.text(-2.15, -1.75, "GMM 3 mom.: $\\hat\\sigma_{eu}$ = 0,79 (0,06)\n$\\hat\\sigma_{es}$ = 0,56 < $\\hat\\sigma_{eu}$", ha="left", va="bottom",
             fontsize=5.8, color=TINTA).set_path_effects(halo)
    ax2.set_xlim(-2.3, 2.1)
    ax2.set_ylim(-2.1, 8.6)
    ax2.set_xlabel("Cambio precio equipo $P_K/P_C$, % anual")
    ax2.set_ylabel("Profundización $I_e/L_u$, % anual")
    ax2.set_title("B. Precio y acumulación de equipo")

    guardar(fig, "fig_a2_korv_internacional.pdf")


# ranura: ancha  usos: Slides02mav.tex (malla endógena EGM frente a VFI en malla discreta)
def fig_a2_egm_vs_vfi(refresh: bool = False) -> None:
    """A2-EGM. Construcción sin max en la malla endógena frente a VFI discreta y ganancia de cómputo."""
    dv = _cargar_a2_resumen()["vfi_egm_dp"]
    demo = dv["egm_demo"]
    bench = pd.DataFrame(dv["benchmarks"])
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: política óptima k'(k) — escalones de VFI en malla gruesa frente a curva suave de EGM
    kf = np.asarray(demo["kg_fine"], dtype=float)
    kpf = np.asarray(demo["kp_egm_fine"], dtype=float)
    kc = np.asarray(demo["kg_coarse"], dtype=float)
    kpc = np.asarray(demo["kp_vfi_coarse"], dtype=float)
    kss = float(demo["k_ss"])

    ax1.plot(kf, kf, color=SPINE, lw=0.85, ls=":", zorder=1)
    ax1.step(kc, kpc, where="mid", color=NOTA, lw=1.25, zorder=3)
    ax1.plot(kf, kpf, **{**S1, "linewidth": 1.65}, zorder=4)
    ax1.scatter([kss], [kss], s=26, facecolors=FONDO, edgecolors=TINTA, lw=1.3, zorder=5)

    ax1.annotate("VFI discreta\n(escalones en malla)", xy=(kc[9], kpc[9]),
                 xytext=(3.45, 2.50), ha="left", va="center", fontsize=5.9, color=NOTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.annotate("EGM suave (invierte\nEuler sin búsqueda)", xy=(kf[32], kpf[32]),
                 xytext=(1.70, 4.55), ha="left", va="top", fontsize=5.9, color=TINTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.text(5.85, 5.55, "45°", ha="right", va="top", fontsize=5.9, color=NOTA).set_path_effects(halo)
    ax1.set_xlim(1.5, 6.1)
    ax1.set_ylim(1.5, 5.8)
    ax1.set_xlabel("Estado endógeno / malla  k")
    ax1.set_ylabel("Elección de capital  k'(k)")
    ax1.set_title("A. Política óptima: EGM vs VFI")

    # Panel B: tiempo de cómputo (ms) en escala logarítmica para N = 100, 300, 800
    xpos = np.arange(len(bench))
    w = 0.34
    b_vfi = bench["ms_vfi"].to_numpy()
    b_egm = bench["ms_egm"].to_numpy()
    ax2.bar(xpos - w / 2, b_vfi, width=w, color=BARRA_COLORES[1], edgecolor=TINTA, lw=0.6, zorder=3)
    ax2.bar(xpos + w / 2, b_egm, width=w, color=BARRA_COLORES[0], edgecolor=TINTA, lw=0.6, zorder=4)
    ax2.set_yscale("log")
    for xi, tv, te, sp in zip(xpos, b_vfi, b_egm, bench["speedup_x"]):
        ax2.text(xi - w / 2, tv * 1.15, f"{tv:.1f}", ha="center", va="bottom", fontsize=5.8, color=TEXTO)
        ax2.text(xi + w / 2, te * 1.15, f"{te:.1f}", ha="center", va="bottom", fontsize=5.8, color=TINTA)
        ax2.text(xi, max(tv, te) * 2.35, f"×{sp:.0f}", ha="center", va="bottom", fontsize=6.0, color=TINTA).set_path_effects(halo)
    ax2.annotate("□ VFI O(N²)   ■ EGM O(N)", xy=(0.03, 0.95), xycoords="axes fraction",
                 ha="left", va="top", fontsize=6.0, color=TINTA).set_path_effects(halo)
    ax2.set_xticks(xpos, [f"N = {n}" for n in bench["n_grid"]], fontsize=6.2)
    ax2.set_ylim(0.4, 1400.0)
    ax2.set_ylabel("Tiempo hasta converger, ms (log)")
    ax2.set_title("B. Ganancia computacional")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_a2_egm_vs_vfi.pdf")


def _cargar_a3_resumen() -> dict:
    """Lee el resumen reproducible de Mazo 3 (o lo genera si falta)."""
    ruta = DATA / "a3_riesgo_incertidumbre.json"
    if not ruta.exists():
        from scripts.riesgo_incertidumbre_a3 import main as _gen_a3
        _gen_a3()
    return json.loads(ruta.read_text(encoding="utf-8"))


# ranura: ancha  usos: Slides03mav.tex (PGD de PTF y precio relativo del equipo en EE. UU., 1947-2024)
def fig_a3_pgd_tfp_equipo(refresh: bool = False) -> None:
    """A3-PGD. Niveles, tendencias cuadráticas e innovaciones de PTF (a_t) y eficiencia de equipo (q_t)."""
    import matplotlib.dates as mdates

    d = _cargar_a3_resumen()["pgd_var_usa"]
    halo = _halo(FONDO)
    fechas = pd.to_datetime(d["dates"])
    fechas_e = fechas[1:]
    a = np.asarray(d["a_100log"], dtype=float)
    q = np.asarray(d["q_100log"], dtype=float)
    ta = np.asarray(d["trend_a"], dtype=float)
    tq = np.asarray(d["trend_q"], dtype=float)
    ea = np.asarray(d["eps_a_1step"], dtype=float)
    eq = np.asarray(d["eps_q_1step"], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=LAMINA["ancha"], sharex=True, layout="constrained")
    ax_a, ax_q = axes[0]
    ax_ea, ax_eq = axes[1]
    ini, fin = fechas[0], fechas[-1]

    for ax in axes.ravel():
        sombrear_recesiones(ax, desde=ini, hasta=fin, refresh=refresh)

    # Panel A: nivel de PTF y tendencia cuadrática
    ax_a.plot(fechas, a, **{**S1, "linewidth": 1.35}, zorder=3)
    ax_a.plot(fechas, ta, **{**S2, "color": NOTA, "linewidth": 1.15}, zorder=2)
    ax_a.text(pd.Timestamp("1950-01-01"), 86.0, "PTF (+93 pts log)", ha="left", va="top",
              fontsize=5.7, color=TINTA).set_path_effects(halo)
    ax_a.text(pd.Timestamp("2023-06-01"), 10.0, "tendencia cuadrática", ha="right", va="bottom",
              fontsize=5.6, color=NOTA).set_path_effects(halo)
    ax_a.set_ylabel("$100\\,\\log A_t$")
    ax_a.set_title("A. PTF acumulada ($a_t$)")

    # Panel B: eficiencia específica del equipo q_t = -log(PERIC_t) y quiebre TIC
    ax_q.plot(fechas, q, **{**S1, "linewidth": 1.35}, zorder=3)
    ax_q.plot(fechas, tq, **{**S2, "color": NOTA, "linewidth": 1.15}, zorder=2)
    ax_q.axvline(pd.Timestamp("1982-01-01"), color=SPINE, lw=0.75, ls=":", zorder=2)
    ax_q.text(pd.Timestamp("1950-01-01"), 345.0, "$q_t = -\\ln(P_e/P_c)$ (+371 pts)", ha="left", va="top",
              fontsize=5.7, color=TINTA).set_path_effects(halo)
    ax_q.text(pd.Timestamp("1983-06-01"), 45.0, "quiebre TIC\n($\\hat\\rho_q = 1,009 > 1$)", ha="left", va="bottom",
              fontsize=5.5, color=NOTA).set_path_effects(halo)
    ax_q.set_ylabel("$100\\,\\log Q_t$")
    ax_q.set_title("B. Eficiencia equipo ($q_t$)")

    # Panel C: innovaciones de PTF
    ax_ea.axhline(0.0, color=SPINE, lw=0.7, zorder=1)
    ax_ea.plot(fechas_e, ea, color=TINTA, lw=0.75, zorder=3)
    ax_ea.text(pd.Timestamp("1956-01-01"), 3.75, "$\\hat\\rho_a = 0,964$,  $\\hat\\sigma_a = 0,89$",
               ha="left", va="top", fontsize=5.7, color=TINTA).set_path_effects(halo)
    ax_ea.set_ylim(-4.2, 4.3)
    ax_ea.set_ylabel("Residuo, pts")
    ax_ea.set_title("C. Innovaciones PTF ($\\hat\\epsilon_{a,t}$)")

    # Panel D: innovaciones del precio relativo del equipo
    ax_eq.axhline(0.0, color=SPINE, lw=0.7, zorder=1)
    ax_eq.plot(fechas_e, eq, color=TEXTO, lw=0.75, zorder=3)
    ax_eq.text(pd.Timestamp("1956-01-01"), 3.75, "autocorr. = 0,55 (pide AR(2) o $\\Delta q_t$)",
               ha="left", va="top", fontsize=5.6, color=NOTA).set_path_effects(halo)
    ax_eq.set_ylim(-4.8, 4.3)
    ax_eq.set_ylabel("Residuo, pts")
    ax_eq.set_title("D. Innovaciones equipo ($\\hat\\epsilon_{q,t}$)")

    for ax in (ax_ea, ax_eq):
        ax.xaxis.set_major_locator(mdates.YearLocator(20))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    guardar(fig, "fig_a3_pgd_tfp_equipo.pdf")


# ranura: ancha  usos: Slides03mav.tex (comparación internacional OCDE de persistencia y volatilidad de a_t y q_t)
def fig_a3_var_aq_paises(refresh: bool = False) -> None:
    """A3-OCDE. Persistencia y volatilidad trimestral de PTF (a_t) frente a equipo (q_t) en 30 economías."""
    ocde = _cargar_a3_resumen()["pgd_ocde"]
    df = pd.DataFrame(ocde["countries"]).set_index("code")
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: persistencia estimada rho_a vs rho_q en 30 países (1995-2024)
    ax1.axvline(1.0, color=SPINE, lw=0.85, ls="--", zorder=1)
    ax1.axhline(1.0, color=SPINE, lw=0.85, ls="--", zorder=1)
    ax1.scatter(df["rho_a"], df["rho_q"], s=16, color=NOTA, alpha=0.58, edgecolors="none", zorder=2)
    for cc, (dx, dy) in [
        ("USA", (-5, 5)), ("DEU", (-5, -5)), ("FRA", (5, 4)),
        ("GBR", (5, 2)), ("JPN", (5, -4)), ("KOR", (5, -4)),
        ("ESP", (-5, -4)), ("MEX", (5, 4)), ("CAN", (-5, -4)),
    ]:
        if cc in df.index:
            rx, ry = float(df.loc[cc, "rho_a"]), float(df.loc[cc, "rho_q"])
            ax1.scatter([rx], [ry], s=24, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax1.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=5.9, color=TINTA, zorder=5).set_path_effects(halo)
    ax1.text(0.66, 1.02, "raíz unitaria ($|\\rho| = 1$)", ha="left", va="bottom",
             fontsize=5.6, color=NOTA).set_path_effects(halo)
    ax1.text(0.66, 0.56, f"Mediana (30 países):\n$\\hat\\rho_a = {ocde['median_rho_a']:.2f}$,  $\\hat\\rho_q = {ocde['median_rho_q']:.2f}$",
             ha="left", va="bottom", fontsize=5.7, color=TINTA).set_path_effects(halo)
    ax1.set_xlim(0.64, 1.05)
    ax1.set_ylim(0.53, 1.07)
    ax1.set_xlabel("Persistencia PTF  $\\hat\\rho_a$")
    ax1.set_ylabel("Persistencia equipo  $\\hat\\rho_q$")
    ax1.set_title("A. Persistencia AR(1), 30 países")

    # Panel B: volatilidad de las innovaciones sigma_a vs sigma_q
    lim_hi = max(float(df["sigma_a_100log"].max()), float(df["sigma_q_100log"].max())) * 1.06
    lim_hi = min(lim_hi, 5.2)
    df_v = df[(df["sigma_a_100log"] <= lim_hi) & (df["sigma_q_100log"] <= lim_hi)]
    ax2.plot([0.3, lim_hi], [0.3, lim_hi], color=SPINE, lw=0.85, ls="--", zorder=1)
    ax2.scatter(df_v["sigma_a_100log"], df_v["sigma_q_100log"], s=16, color=NOTA, alpha=0.58, edgecolors="none", zorder=2)
    for cc, (dx, dy) in [
        ("USA", (5, -4)), ("DEU", (5, -4)), ("FRA", (-4, 5)),
        ("GBR", (5, 3)), ("JPN", (5, 3)), ("KOR", (5, 3)),
        ("ESP", (-5, 3)), ("MEX", (-5, 4)), ("SWE", (5, -3)),
    ]:
        if cc in df_v.index:
            rx, ry = float(df_v.loc[cc, "sigma_a_100log"]), float(df_v.loc[cc, "sigma_q_100log"])
            ax2.scatter([rx], [ry], s=24, color=TINTA, zorder=4)
            ha = "left" if dx >= 0 else "right"
            ax2.annotate(cc, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va="center", fontsize=5.9, color=TINTA, zorder=5).set_path_effects(halo)
    n_q_gt_a = int((df["sigma_q_100log"] > df["sigma_a_100log"]).sum())
    ax2.text(0.45, lim_hi - 0.22, f"Arriba de 45° ($\\hat\\sigma_q > \\hat\\sigma_a$):\n{n_q_gt_a} de {len(df)} economías",
             ha="left", va="top", fontsize=5.7, color=TINTA).set_path_effects(halo)
    ax2.set_xlim(0.35, lim_hi)
    ax2.set_ylim(0.35, lim_hi)
    ax2.set_xlabel("Volatilidad PTF  $\\hat\\sigma_a$, %")
    ax2.set_ylabel("Volatilidad equipo  $\\hat\\sigma_q$, %")
    ax2.set_title("B. Volatilidad: PTF vs equipo")

    guardar(fig, "fig_a3_var_aq_paises.pdf")


# ranura: ancha  usos: Slides03mav.tex (volatilidades GARCH(1,1) y correlación dinámica DCC de PTF y equipo)
def fig_a3_garch_dcc_aq(refresh: bool = False) -> None:
    """A3-DCC. Volatilidades condicionales GARCH(1,1) y correlación dinámica DCC de (eps_a, eps_q)."""
    import matplotlib.dates as mdates

    gd = _cargar_a3_resumen()["garch_dcc"]
    halo = _halo(FONDO)
    fechas = pd.to_datetime(gd["dates"])
    sa = np.asarray(gd["sigma_a"], dtype=float)
    sq = np.asarray(gd["sigma_q"], dtype=float)
    rc = np.asarray(gd["dcc_rho"], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], sharex=True, layout="constrained")
    ini, fin = fechas[0], fechas[-1]
    sombrear_recesiones(ax1, desde=ini, hasta=fin, refresh=refresh)
    sombrear_recesiones(ax2, desde=ini, hasta=fin, refresh=refresh)

    # Panel A: volatilidades condicionales GARCH(1,1)
    ax1.plot(fechas, sq, **{**S2, "color": NOTA, "linewidth": 1.15}, zorder=2)
    ax1.plot(fechas, sa, **{**S1, "linewidth": 1.25}, zorder=3)
    ax1.text(0.03, 0.96, "continua: PTF ($\\hat\\sigma_{a,t}$)   guiones: equipo ($\\hat\\sigma_{q,t}$)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=5.5, color=TINTA).set_path_effects(halo)
    ax1.annotate("petróleo: $\\hat\\sigma_q = 3,7$",
                 xy=(pd.Timestamp("1975-04-01"), 3.50), xytext=(pd.Timestamp("1980-06-01"), 3.25),
                 ha="left", va="center", fontsize=5.6, color=NOTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.annotate("COVID: $\\hat\\sigma_a = 2,3$",
                 xy=(pd.Timestamp("2020-07-01"), 2.30), xytext=(pd.Timestamp("1997-01-01"), 2.35),
                 ha="left", va="center", fontsize=5.6, color=TINTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.text(pd.Timestamp("1995-01-01"), 0.34, "Gran Moderación (1984–2007)",
             ha="center", va="bottom", fontsize=5.6, color=TINTA).set_path_effects(halo)
    ax1.set_ylim(0.25, 4.05)
    ax1.set_ylabel("Volatilidad cond., pts log")
    ax1.set_title("A. Volatilidad GARCH(1,1)")

    # Panel B: correlación condicional dinámica DCC
    qbar = float(gd["dcc"]["Qbar_01"])
    ax2.axhline(0.0, color=SPINE, lw=0.7, ls=":", zorder=1)
    ax2.axhline(qbar, color=NOTA, lw=0.85, ls="--", zorder=2)
    ax2.plot(fechas, rc, **{**S1, "linewidth": 1.15}, zorder=3)
    ax2.text(pd.Timestamp("1950-01-01"), qbar + 0.02, f"media = +{qbar:.2f}",
             ha="left", va="bottom", fontsize=5.6, color=NOTA).set_path_effects(halo)
    ax2.annotate("2008–09 y 2020:\nmayor comovimiento",
                 xy=(pd.Timestamp("2009-01-01"), 0.38),
                 xytext=(pd.Timestamp("1976-01-01"), 0.42),
                 ha="left", va="top", fontsize=5.6, color=TINTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax2.set_ylim(-0.19, 0.47)
    ax2.set_ylabel("Correlación cond.  $\\hat\\rho_{aq,t}$")
    ax2.set_title("B. Correlación dinámica DCC")

    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(mdates.YearLocator(20))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    guardar(fig, "fig_a3_garch_dcc_aq.pdf")


# ranura: ancha  usos: Slides03mav.tex (ahorro precautorio en dp.solve_mod y RBC orden 1 vs orden 2 vs global)
def fig_a3_dp_precautorio_rbc(refresh: bool = False) -> None:
    """A3-DP. Reglas de ahorro precautorio (EGM) y desplazamiento del capital bajo riesgo (dsge vs dp.Model)."""
    dd = _cargar_a3_resumen()["dp_dsge"]
    cur = dd["demo_curves_gamma2_sig020"]
    rbc_rows = pd.DataFrame(dd["rbc_order1_order2_dp"])
    halo = _halo(FONDO)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")

    # Panel A: ahorro neto a'(a, z) - a en 3 estados de ingreso + densidad estacionaria g*(a)
    ag = np.asarray(cur["a_grid"], dtype=float)
    da_lo = np.asarray(cur["da_low"], dtype=float)
    da_mi = np.asarray(cur["da_mid"], dtype=float)
    da_hi = np.asarray(cur["da_high"], dtype=float)
    dist_a = np.asarray(cur["marg_dist_a"], dtype=float)

    m_vis = ag <= 16.0
    ax1.axhline(0.0, color=SPINE, lw=0.8, ls=":", zorder=1)
    # Escalar densidad estacionaria suavemente en la base para lectura conjunta
    dens_scaled = -0.58 + 3.2 * (dist_a[m_vis] / max(float(dist_a[m_vis].max()), 1e-8)) * 0.16
    ax1.fill_between(ag[m_vis], -0.58, dens_scaled, color=BARRA_COLORES[1], alpha=0.45, zorder=1)
    ax1.plot(ag[m_vis], da_hi[m_vis], **{**S1, "linewidth": 1.45}, zorder=4)
    ax1.plot(ag[m_vis], da_mi[m_vis], **{**S2, "linewidth": 1.35}, zorder=3)
    ax1.plot(ag[m_vis], da_lo[m_vis], **{**S3, "color": NOTA, "linewidth": 1.25}, zorder=3)

    # Cruce de riqueza objetivo donde da_mid = 0
    idx_z = int(np.argmin(np.abs(da_mi[m_vis])))
    a_star = float(ag[m_vis][idx_z])
    ax1.scatter([a_star], [0.0], s=24, facecolors=FONDO, edgecolors=TINTA, lw=1.2, zorder=5)
    ax1.annotate(f"colchón objetivo\n$a^* \\approx {a_star:.1f}$", xy=(a_star, 0.0), xytext=(a_star + 2.4, 0.24),
                 ha="left", va="bottom", fontsize=5.8, color=TINTA,
                 arrowprops={**FLECHA, "shrinkB": 2}).set_path_effects(halo)
    ax1.text(9.8, 0.50, "ingreso alto ($z_6$)", ha="left", va="top", fontsize=5.7, color=TINTA).set_path_effects(halo)
    ax1.text(8.5, -0.09, "mediano ($z_4$)", ha="left", va="top", fontsize=5.6, color=TEXTO).set_path_effects(halo)
    ax1.text(5.2, -0.34, "ingreso bajo ($z_2$: desahorra)", ha="left", va="top", fontsize=5.6, color=NOTA).set_path_effects(halo)
    ax1.text(15.6, -0.55, "masa estacionaria $g^*(a)$", ha="right", va="bottom", fontsize=5.5, color=NOTA).set_path_effects(halo)
    ax1.set_xlim(0.0, 16.0)
    ax1.set_ylim(-0.58, 0.68)
    ax1.set_xlabel("Activos actuales  $a$  (salarios)")
    ax1.set_ylabel("Ahorro neto  $a'(a, z) - a$")
    ax1.set_title("A. Colchón precautorio (EGM)")

    # Panel B: exceso precautorio de capital (% sobre k_ss) en el RBC estocástico
    xpos = np.arange(len(rbc_rows))
    w = 0.34
    k_ss = float(dd["k_ss"])
    pct_o2 = 100.0 * (rbc_rows["k_punto_fijo_a0_orden2"].to_numpy() - k_ss) / k_ss
    pct_dp = rbc_rows["pct_precautorio_Ek_dp"].to_numpy()

    ax2.axhline(0.0, color=SPINE, lw=0.8, zorder=1)
    ax2.bar(xpos - w / 2, pct_o2, width=w, color=BARRA_COLORES[1], edgecolor=TINTA, lw=0.6, zorder=3)
    ax2.bar(xpos + w / 2, pct_dp, width=w, color=BARRA_COLORES[0], edgecolor=TINTA, lw=0.6, zorder=4)
    for xi, v2, vdp in zip(xpos, pct_o2, pct_dp):
        ax2.text(xi - w / 2, v2 + 0.14, f"+{v2:.2f}%", ha="center", va="bottom", fontsize=5.6, color=TEXTO)
        ax2.text(xi + w / 2, vdp + 0.14, f"+{vdp:.2f}%", ha="center", va="bottom", fontsize=5.7, color=TINTA)
    ax2.text(0.03, 0.96, "Orden 1 (certeza equiv.): 0,00%\n□ 2.° orden (dsge)   ■ Global (dp.Model)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=5.6, color=TINTA).set_path_effects(halo)
    ax2.set_xticks(xpos, [f"$\\sigma_a = {s*100:.1f}\\%$" for s in rbc_rows["sigma_a"]], fontsize=6.0)
    ax2.set_ylim(-0.2, 7.65)
    ax2.set_ylabel("Capital sobre $k_{ss}$, %")
    ax2.set_title("B. Exceso de capital bajo riesgo")
    ax2.grid(axis="x", visible=False)

    guardar(fig, "fig_a3_dp_precautorio_rbc.pdf")


def _validar_argv(argv: list[str]) -> str | None:
    """Devuelve un mensaje de error si hay algo que no entendemos, o None."""
    esperando_valor = False
    for a in argv:
        if esperando_valor and not a.startswith("-"):
            esperando_valor = False
            continue
        esperando_valor = False
        if not a.startswith("-"):
            return f"argumento suelto sin bandera: {a!r}"
        if a not in _BANDERAS:
            cerca = [b for b in sorted(_BANDERAS)
                     if b.lstrip("-").startswith(a.lstrip("-")[:3])]
            sug = f" ¿Querías {' o '.join(cerca)}?" if cerca else ""
            return f"bandera desconocida: {a!r}.{sug}"
        if a in _BANDERAS_CON_VALOR:
            esperando_valor = True
    return None


def main(argv: list[str]) -> int:
    problema = _validar_argv(argv)
    if problema:
        print(f"[error] {problema}\n{_USO}")
        return 2
    if {"--ayuda", "-h", "--help"} & set(argv):
        print(_USO)
        return 0
    refresh = "--refresh" in argv
    congelar = "--congelar-datos" in argv
    # La red se abre solo si se pide: --vivo, --refresh (que ya significaba
    # "vuelve a descargar") o --congelar-datos (que baja el vintage nuevo).
    if "--vivo" in argv or refresh or congelar:
        abrir_red(True)
    solo = None
    for bandera in ("--solo", "--figura"):
        if bandera in argv:
            k = argv.index(bandera)
            if k + 1 >= len(argv) or argv[k + 1].startswith("-"):
                print(f"[error] {bandera} necesita el nombre de una figura\n{_USO}")
                return 2
            solo = argv[k + 1]
    if "--verificar-datos" in argv:
        return 1 if verificar_datos() else 0
    if congelar:
        refresh = True
        k = argv.index("--congelar-datos")
        nuevo = (argv[k + 1] if k + 1 < len(argv)
                 and not argv[k + 1].startswith("-") else None)
    setup_style()
    DATA.mkdir(exist_ok=True)
    GRAPHS.mkdir(exist_ok=True)
    sincronizar_datos()
    print("[datos] " + ("VIVO — la red está abierta" if red_abierta()
                        else f"CONGELADOS — paquete {BUNDLE_NOMBRE}, "
                             "red cerrada"))

    obligatorias = [
        ("fig_alfred_pib_2008q4", fig_alfred_pib),
        ("fig_mankiw_shapiro_cross_country", fig_mankiw_shapiro_cross_country),
        ("fig_qna_largo_composicion", fig_qna_largo_composicion),
        ("fig_peric_piric", fig_peric_piric),
        ("fig_dram_2026", fig_dram_2026),
        ("fig_hp_vs_hamilton", fig_hp_vs_hamilton),
        ("fig_fernald_ptf", fig_fernald),
        ("fig_gali_bq_horas", fig_gali),
        ("fig_beveridge_eua", fig_beveridge),
        # --- tanda 2: figuras pendientes de los mazos A2–B2 ---
        ("fig_urate_mex_usa", fig_urate_mex_usa),
        ("fig_scb_participaciones", fig_scb_participaciones),
        ("fig_termometros_incertidumbre", fig_termometros),
        ("fig_gar_densidades", fig_gar_densidades),
        ("fig_pgd_fernald", fig_pgd_fernald),
        ("fig_garch_sigma", fig_garch_sigma),
        ("fig_tauchen_vs_rouwenhorst", fig_tauchen_vs_rouwenhorst),
        ("fig_bkk_quantity_anomaly", fig_bkk_quantity_anomaly),
        ("fig_bkk_anomalia_resumen", fig_bkk_anomalia_resumen),
        ("fig_shimer_f_s", fig_shimer_f_s),
        ("fig_slutsky_ruido_vs_ciclo", fig_slutsky),
        ("fig_margen_extensivo_intensivo", fig_margen_extensivo_intensivo),
        ("fig_ip_share_pnfi", fig_ip_share_pnfi),
        ("fig_lp_epu_indpro", fig_lp_epu_indpro),
        # --- tanda 3: figuras pendientes de los mazos B1 y B2 ---
        ("fig_tcu_indpro", fig_tcu_indpro),
        ("fig_q_tobin_lp", fig_q_tobin_lp),
        ("fig_hist_inversion", fig_hist_inversion),
        ("fig_ag_sigma_cy", fig_ag_sigma_cy),
        ("fig_margen_ciclico", fig_margen_ciclico),
        ("fig_abril2020_usa_mex", fig_abril2020_usa_mex),
        ("fig_flujos_cps", fig_flujos_cps),
        ("fig_shimer_puzzle", fig_shimer_puzzle),
        ("fig_eficiencia_matching", fig_eficiencia_matching),
        ("fig_ia_event_study", fig_ia_event_study),
        # --- tanda 4: "A5 + remate" (mazo A5 + Beveridge regenerada) ---
        ("fig_multiplicador_tres_vias", fig_multiplicador_tres_vias),
        ("fig_lp_vs_svar_gali", fig_lp_vs_svar_gali),
        ("fig_fisher_fevd", fig_fisher_fevd),
        ("fig_rz_multiplicadores", fig_rz_multiplicadores),
        ("fig_rz_regimenes", fig_rz_regimenes),
        ("fig_austeridad_panel_lp", fig_austeridad_panel_lp),
        ("fig_epu_mex_irf", fig_epu_mex_irf),
        ("fig_rotacion_bq", fig_rotacion_bq),
        ("fig_gali_paises", fig_gali_paises),
        ("fig_fisher_paises", fig_fisher_paises),
        ("fig_regimen_discreto_vs_suave", fig_regimen_discreto_vs_suave),
        ("fig_rz_ratios_fiscales", fig_rz_ratios_fiscales),
        ("fig_epu_paises", fig_epu_paises),
        ("fig_ltui_banxico", fig_ltui_banxico),
        # --- tanda 5: figuras de MODELO (Python puro, sin Dynare) ---
        ("fig_monopolistic_irf", fig_monopolistic_irf),
        ("fig_irf_sigma_rbc", fig_irf_sigma_rbc),
        ("fig_phase_diagram", fig_phase_diagram),
        ("fig_neoclasico_pf_irf", fig_neoclasico_pf_irf),
        # --- tanda 6: RBC del mazo A4 (Klein QZ, sin Dynare) ---
        ("fig_rbc_irf_ll", fig_rbc_irf_ll),
        ("fig_rbc_irf_transitorio", fig_rbc_irf_transitorio),
        ("fig_rbc_irf_ll_sensibilidad_nu", fig_rbc_irf_ll_sensibilidad_nu),
        ("fig_rbc_irf_ll_nn", fig_rbc_irf_ll_nn),
        ("fig_rbc_vd_ll_nn", fig_rbc_vd_ll_nn),
        ("fig_rbc_irf_nn_sensibilidad_nu", fig_rbc_irf_nn_sensibilidad_nu),
        ("fig_rbc_vd_nn_sensibilidad_nu", fig_rbc_vd_nn_sensibilidad_nu),
        ("fig_rbc_irf_nn_sensibilidad_sigma", fig_rbc_irf_nn_sensibilidad_sigma),
        ("fig_rbc_vd_nn_sensibilidad_sigma", fig_rbc_vd_nn_sensibilidad_sigma),
        ("fig_rbc_irf_multiple_shocks", fig_rbc_irf_multiple_shocks),
        ("fig_rbc_vd_multiple_shocks", fig_rbc_vd_multiple_shocks),
        # --- tanda 7: mecanismos competitivos del mazo B1 (Klein QZ) ---
        ("fig_b1_capital_adj_cost", fig_b1_capital_adj_cost),
        ("fig_b1_investment_adj_cost", fig_b1_investment_adj_cost),
        ("fig_b1_variable_use", fig_b1_variable_use),
        ("fig_b1_indivisible_labor", fig_b1_indivisible_labor),
        ("fig_b1_nonseparable_utility", fig_b1_nonseparable_utility),
        # --- tanda 8: bloque EMPÍRICO de A5 (VAR/LP) + labor share de A1 ---
        ("fig_datos_gali", fig_datos_gali),
        ("fig_irf_var_gali", fig_irf_var_gali),
        ("fig_irf_cum_var_gali", fig_irf_cum_var_gali),
        ("fig_fevd_var_gali", fig_fevd_var_gali),
        ("fig_comparacion_irfs_gali", fig_comparacion_irfs_gali),
        ("fig_productivity_lp_irf", fig_productivity_lp_irf),
        ("fig_productivity_lp_fevd", fig_productivity_lp_fevd),
        ("fig_government_lp_irf", fig_government_lp_irf),
        ("fig_government_lp_fevd", fig_government_lp_fevd),
        ("fig_labor_share_usa", fig_labor_share_usa),
        # --- regeneración B&N de un ráster del mazo A1 ---
        ("fig_ky_nipa3", fig_ky_nipa3),
        # --- tanda 9: último ráster a color del curso (mazo A4) ---
        ("fig_prudencia", fig_prudencia),
        # --- tanda 10: fusión del hilo CTEI (precio del equipo + IA) en A1/A2 ---
        ("fig_korv_prima_oferta", fig_korv_prima_oferta),
        # --- tanda 12: mazo A6 (Aiyagari resuelto: Tauchen + VFI + bisección) ---
        ("fig_a6_lorenz_riqueza", fig_a6_lorenz_riqueza),
        ("fig_a6_politica_ahorro", fig_a6_politica_ahorro),
        ("fig_a6_distribucion_riqueza", fig_a6_distribucion_riqueza),
        ("fig_a6_transicion_loteria", fig_a6_transicion_loteria),
        ("fig_a6_distribucion_conjunta", fig_a6_distribucion_conjunta),
        ("fig_a6_precautorio_horas", fig_a6_precautorio_horas),
        ("fig_a6_distribucion_choques", fig_a6_distribucion_choques),
        ("fig_a6_dos_activos", fig_a6_dos_activos),
        ("fig_a6_transferencias_dos_activos", fig_a6_transferencias_dos_activos),
        ("fig_a6_enigh_gradiente", fig_a6_enigh_gradiente),
        ("fig_a6_equilibrio_r", fig_a6_equilibrio_r),
        ("fig_a6_ks_irfs", fig_a6_ks_irfs),
        # --- tanda 12: cierre nominal del mazo B2 ---
        ("fig_inflacion_2021_eua_mex", fig_inflacion_2021_eua_mex),
        # --- tanda 13: revisión integrada B1 / A4 / B2 ---
        ("fig_b1_tfp_util_bfk", fig_b1_tfp_util_bfk),
        ("fig_b1_soe_cross_country_nx", fig_b1_soe_cross_country_nx),
        ("fig_a4_autocorrelograma_eua", fig_a4_autocorrelograma_eua),
        ("fig_b2_margenes_paises", fig_b2_margenes_paises),
        ("fig_b2_inflacion_paises", fig_b2_inflacion_paises),
        ("fig_b2_calvo_vs_rotemberg", fig_b2_calvo_vs_rotemberg),
        ("fig_b2_estimacion_margenes", fig_b2_estimacion_margenes),
        ("fig_b2_nk_3eq_irfs", fig_b2_nk_3eq_irfs),
        ("fig_b2_rank_vs_hank", fig_b2_rank_vs_hank),
        ("fig_b2_merz_andolfatto_irfs", fig_b2_merz_andolfatto_irfs),
        ("fig_b2_enoe_flujos", fig_b2_enoe_flujos),
        ("fig_b2_beveridge_equilibrio", fig_b2_beveridge_equilibrio),
        ("fig_b2_shimer_mecanismos", fig_b2_shimer_mecanismos),
        ("fig_b1_labor_institutions", fig_b1_labor_institutions),
        ("fig_a4_produccion_domestica_ces", fig_a4_produccion_domestica_ces),
        ("fig_a4_rbc_vs_datos", fig_a4_rbc_vs_datos),
        ("fig_a4_monetario_miu_cia", fig_a4_monetario_miu_cia),
        ("fig_b1_home_prod_ces", fig_b1_home_prod_ces),
        ("fig_b1_soe_impulse_fevd", fig_b1_soe_impulse_fevd),
        ("fig_b1_trabajo_comparado", fig_b1_trabajo_comparado),
        ("fig_b1_incertidumbre_garch_irf", fig_b1_incertidumbre_garch_irf),
        ("fig_b1_empresas_ss", fig_b1_empresas_ss),
        ("fig_b1_soe_sgu_irf", fig_b1_soe_sgu_irf),
        ("fig_b1_soe_completo_irf", fig_b1_soe_completo_irf),
        ("fig_b1_mex_crisis_82_95", fig_b1_mex_crisis_82_95),
        # --- tanda 11: economía pequeña y abierta (mazo B1) ---
        ("fig_soe_momentos", fig_soe_momentos),
        ("fig_mex_sigma_convenciones", fig_mex_sigma_convenciones),
        ("fig_soe_ratio_seccion_cruzada", fig_soe_ratio_seccion_cruzada),
        ("fig_mex_sigma_vintages", fig_mex_sigma_vintages),
        ("fig_base_fija_vs_encadenado", fig_base_fija_vs_encadenado),
        ("fig_mex_encadenado_vs_base_fija", fig_mex_encadenado_vs_base_fija),
        ("fig_ficha_medicion_ranking", fig_ficha_medicion_ranking),
        # --- capstone del mazo A4: contabilidad del ciclo económico ---
        ("fig_bca_cunas_gr_covid", fig_bca_cunas_gr_covid),
        # --- tanda 14: rediseño Mazo 1 (Slides1: largo plazo -> corto plazo) ---
        ("fig_a1_convergencia", fig_a1_convergencia),
        ("fig_a1_kaldor_cy_crecimiento", fig_a1_kaldor_cy_crecimiento),
        ("fig_a1_precios_equipo_fx", fig_a1_precios_equipo_fx),
        ("fig_a1_fisco_largo_plazo", fig_a1_fisco_largo_plazo),
        ("fig_a1_trabajo_anual", fig_a1_trabajo_anual),
        ("fig_a1_consumo_duraderos_rbc", fig_a1_consumo_duraderos_rbc),
        ("fig_a1_monetario_financiero", fig_a1_monetario_financiero),
        # --- tanda 15: rediseño Mazo 2 (Slides2: fases+TVC, 2 capitales, KORV KLEMS, intangibles, EGM) ---
        ("fig_a2_diagrama_fases_tvc", fig_a2_diagrama_fases_tvc),
        ("fig_a2_dos_capitales_irf", fig_a2_dos_capitales_irf),
        ("fig_a2_intangibles_equipo", fig_a2_intangibles_equipo),
        ("fig_a2_korv_internacional", fig_a2_korv_internacional),
        ("fig_a2_egm_vs_vfi", fig_a2_egm_vs_vfi),
        # --- tanda 16: rediseño Mazo 3 (Slides3: PGD/VAR (a,q), OCDE, GARCH/DCC, precautorio dp.Model) ---
        ("fig_a3_pgd_tfp_equipo", fig_a3_pgd_tfp_equipo),
        ("fig_a3_var_aq_paises", fig_a3_var_aq_paises),
        ("fig_a3_garch_dcc_aq", fig_a3_garch_dcc_aq),
        ("fig_a3_dp_precautorio_rbc", fig_a3_dp_precautorio_rbc),
    ]
    opcionales = [
        ("fig_kaldor_ratios", fig_kaldor),
        ("fig_labor_share_klems", fig_labor_share),
        ("fig_bbui_vs_epu", fig_bbui_vs_epu),
    ]
    if "--listar" in argv:
        print(f"{len(obligatorias)} obligatoria(s) y {len(opcionales)} "
              f"opcional(es):")
        for n, _ in obligatorias:
            print(f"  {n}")
        for n, _ in opcionales:
            print(f"  {n}  (opcional)")
        return 0
    if solo is not None:
        obligatorias = [(n, f) for n, f in obligatorias if n == solo]
        opcionales = [(n, f) for n, f in opcionales if n == solo]
        if not obligatorias and not opcionales:
            print(f"[error] figura desconocida: {solo!r}. "
                  f"Usa --listar para ver los nombres.")
            return 2

    fallos = []
    for nombre, fn in obligatorias:
        print(f"[{nombre}]")
        try:
            fn(refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            fallos.append((nombre, exc))
            print(f"  [ERROR] {exc}")
    for nombre, fn in opcionales:
        print(f"[{nombre}] (opcional)")
        try:
            fn(refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            print(f"  [omitida] {exc}")

    if fallos:
        print(f"\n{len(fallos)} figura(s) obligatoria(s) fallaron:")
        for nombre, exc in fallos:
            print(f"  - {nombre}: {exc}")
        if congelar:
            print("  [paquete] NO se congela nada con figuras rotas")
        return 1
    if congelar:
        print("\n[congelando datos]")
        congelar_datos(nuevo)
    print("\nTodas las figuras obligatorias generadas en", GRAPHS)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

# Macroeconomía Avanzada (MAV) · ITAM

Materiales oficiales del curso *Macroeconomía Avanzada* de Jorge Alonso-Ortiz (ITAM, otoño 2026), construidos íntegramente con [puremacro](https://jorgealonsoortiz.work/puremacro/).

| | |
|---|---|
| **Página del curso** | <https://jorgealonsoortiz.work/macro-avanzada/> |
| **Portal de diapositivas (Slides 1–8)** | <https://jalonso1979.github.io/puremacro/curso/diapositivas/> |
| **Código, modelos y salidas** | <https://github.com/jalonso1979/puremacro/tree/main/curso> |

## Slides 1–8 y materiales respectivos

| Mazo | Tema | PDF | Scripts (`scripts/`) | Modelos `.mod` | Salidas y notas |
|---|---|---|---|---|---|
| **Slides 1** (A1, sem. 1–2) | Contabilidad nacional y hechos estilizados de largo y corto plazo (80 pág.) | [`Slides1.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides1.pdf) | `hechos_estilizados_a1.py`, `comparaciones_internacionales_a1.py`, `contrastes_empiricos_a1.py` (+5) | — | [`outputs/slides1/`](outputs/slides1/) |
| **Slides 2** (A2, sem. 3–4) | El modelo neoclásico de crecimiento (77 pág.) | [`Slides2.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides2.pdf) | `modelos_crecimiento_a2.py`, `contrastes_anotaciones_a2.py`, `calibracion_eua_a2.py` (+2) | [`modelos/`](modelos/) (1) | [`outputs/slides2/`](outputs/slides2/) |
| **Slides 3** (A3, sem. 5) | Riesgo, incertidumbre y mercados contingentes (40 pág.) | [`Slides3.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides3.pdf) | `riesgo_incertidumbre_a3.py`, `construir_corpus_bancos_centrales.py` | — | [`outputs/slides3/`](outputs/slides3/) |
| **Slides 4** (A4, sem. 7–8) | Fluctuaciones económicas y el modelo RBC (94 pág.) | [`Slides4.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides4.pdf) | `bellman_rbc_a4.py`, `ciclo_monetario_a4.py`, `ciclos_rbc_a4.py` (+9) | [`modelos/`](modelos/) (8) | [`outputs/slides4/`](outputs/slides4/) |
| **Slides 5** (A5, sem. 9–10) | Identificación empírica de choques estructurales (60 pág.) | [`Slides5.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides5.pdf) | `identificacion_a5.py`, `nubes_margenes_a5.py`, `riesgo_reversible_a5.py` (+3) | — | [`outputs/slides5/`](outputs/slides5/) |
| **Slides 6** (A6, sem. 11) | Mercados incompletos, heterogeneidad y riesgo agregado (60 pág.) | [`Slides6.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides6.pdf) | `aiyagari_usa_a6.py`, `ciclos_ks_participacion_a6.py`, `colas_distribucion_a6.py` (+35) | — | [`outputs/slides6/`](outputs/slides6/) |
| **Slides 7** (B1, sem. 13–14) | Mecanismos: trabajo, capital y economía pequeña y abierta (84 pág.) | [`Slides7.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides7.pdf) | `empresas_heterogeneas_b1.py`, `momentos_capital_b1.py`, `momentos_soe_b1.py` (+5) | [`modelos/`](modelos/) (12) | [`outputs/slides7/`](outputs/slides7/) |
| **Slides 8** (B2, sem. 15–16) | Mercados no competitivos: precios rígidos y fricciones laborales (77 pág.) | [`Slides8.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides8.pdf) | `asimetria_zlb_b2.py`, `ciclos_dmp_b2.py`, `hank_puente_b2.py` (+2) | [`modelos/`](modelos/) (4) | [`outputs/slides8/`](outputs/slides8/) |

## Estructura del paquete

- `site/diapositivas/Slides1.pdf` … `Slides8.pdf`: los ocho mazos limpios del curso en PDF.
- `scripts/` más `figuras_curso.py` y `mav_plot_style.py`: scripts en Python que reproducen las estimaciones, simulaciones, calibraciones y gráficas de cada mazo sobre datos congelados.
- `modelos/`: archivos `.mod` de equilibrio general estocástico (RBC, extensiones monetarias/fiscales, utilización variable, costos de ajuste, economía pequeña y abierta, Nuevo Keynesiano, ZLB/OccBin y búsqueda laboral).
- `outputs/slides1/` … `outputs/slides8/`: cuadros verificados en CSV/JSON, matrices de sistemas lineales y notas técnicas de reproducción (`REVISION.md`) de cada mazo.
- `data_curso/`: instantáneas congeladas de datos públicos (FRED, OCDE, INEGI, PWT, EU-KLEMS, BIS, SCF, etc.). Consulte [`data_curso/FUENTES.md`](data_curso/FUENTES.md) para atribuciones y citas.

*(Los cuadernos históricos `T00`–`T09` y laboratorios preliminares se conservan archivados en el tag `legacy-course-2026-pre-slides-cleanup`.)*

## Reproducción local

Requiere Python 3.12+ y `puremacro >= 6.7.0`:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/jalonso1979/puremacro.git
cd puremacro
git sparse-checkout set curso
python -m pip install "puremacro[io]>=6.7.0" statsmodels arch scipy matplotlib pandas
cd curso
MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache python figuras_curso.py --verificar-datos
MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache python -m scripts.hechos_estilizados_a1
```

## Laboratorios para el navegador

Los [laboratorios de las ocho clases](../playground/slides_labs/) usan NumPy y se pueden ejecutar en Pyodide. Cada clase tiene una versión en español y otra en inglés, desde `slide_01_es.py` hasta `slide_08_en.py`. Los programas de réplica del curso se conservan por separado.

## Licencia

El código es MIT. Las diapositivas están bajo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es) citando «Jorge Alonso-Ortiz, *Macroeconomía Avanzada*, ITAM». Los datos pertenecen a sus publicadores originales ([`data_curso/FUENTES.md`](data_curso/FUENTES.md)).

---

# Advanced Macroeconomics (MAV) · ITAM

Official materials for Jorge Alonso-Ortiz's *Advanced Macroeconomics* course (ITAM, fall 2026), built on [puremacro](https://jorgealonsoortiz.work/puremacro/).

| Deck | Topic | PDF | Scripts (`scripts/`) | `.mod` Models | Verified Outputs |
|---|---|---|---|---|---|
| **Slides 1** (A1, wk. 1–2) | National accounts and long- and short-run stylized facts (80 pp.) | [`Slides1_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides1_EN.pdf) | `hechos_estilizados_a1.py`, `comparaciones_internacionales_a1.py`, `contrastes_empiricos_a1.py` (+5) | — | [`outputs/slides1/`](outputs/slides1/) |
| **Slides 2** (A2, wk. 3–4) | The neoclassical growth model (77 pp.) | [`Slides2_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides2_EN.pdf) | `modelos_crecimiento_a2.py`, `contrastes_anotaciones_a2.py`, `calibracion_eua_a2.py` (+2) | [`modelos/`](modelos/) (1) | [`outputs/slides2/`](outputs/slides2/) |
| **Slides 3** (A3, wk. 5) | Risk, uncertainty and contingent markets (40 pp.) | [`Slides3_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides3_EN.pdf) | `riesgo_incertidumbre_a3.py`, `construir_corpus_bancos_centrales.py` | — | [`outputs/slides3/`](outputs/slides3/) |
| **Slides 4** (A4, wk. 7–8) | Economic fluctuations and the RBC model (94 pp.) | [`Slides4_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides4_EN.pdf) | `bellman_rbc_a4.py`, `ciclo_monetario_a4.py`, `ciclos_rbc_a4.py` (+9) | [`modelos/`](modelos/) (8) | [`outputs/slides4/`](outputs/slides4/) |
| **Slides 5** (A5, wk. 9–10) | Empirical identification of structural shocks (60 pp.) | [`Slides5_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides5_EN.pdf) | `identificacion_a5.py`, `nubes_margenes_a5.py`, `riesgo_reversible_a5.py` (+3) | — | [`outputs/slides5/`](outputs/slides5/) |
| **Slides 6** (A6, wk. 11) | Incomplete markets, heterogeneity and aggregate risk (60 pp.) | [`Slides6_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides6_EN.pdf) | `aiyagari_usa_a6.py`, `ciclos_ks_participacion_a6.py`, `colas_distribucion_a6.py` (+35) | — | [`outputs/slides6/`](outputs/slides6/) |
| **Slides 7** (B1, wk. 13–14) | Mechanisms: labor, capital and the small open economy (84 pp.) | [`Slides7_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides7_EN.pdf) | `empresas_heterogeneas_b1.py`, `momentos_capital_b1.py`, `momentos_soe_b1.py` (+5) | [`modelos/`](modelos/) (12) | [`outputs/slides7/`](outputs/slides7/) |
| **Slides 8** (B2, wk. 15–16) | Non-competitive markets: sticky prices and labor-market frictions (77 pp.) | [`Slides8_EN.pdf`](https://jalonso1979.github.io/puremacro/curso/diapositivas/Slides8_EN.pdf) | `asimetria_zlb_b2.py`, `ciclos_dmp_b2.py`, `hank_puente_b2.py` (+2) | [`modelos/`](modelos/) (4) | [`outputs/slides8/`](outputs/slides8/) |

- **Course webpage:** <https://jorgealonsoortiz.work/macro-avanzada/en/>
- The [eight NumPy labs](../playground/slides_labs/) run in Pyodide. Each has an English and a Spanish edition, from `slide_01_en.py` to `slide_08_es.py`.
- **Slides 1–8 portal:** <https://jalonso1979.github.io/puremacro/curso/en/slides/>
- **English figure labels:** run `python -m scripts.figuras_en figuras_curso --solo fig_a1_trabajo_anual` from the course directory. Outputs are written to `graphs_en/`.
- **Historical archive tag:** `legacy-course-2026-pre-slides-cleanup`
- **Licence:** Code is MIT; slides are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); data retain their original publishers' terms ([`data_curso/FUENTES.md`](data_curso/FUENTES.md)).

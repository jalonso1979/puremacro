# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # puremacro en tu navegador (Pyodide Lab 2.0)
#
# Bienvenido al laboratorio interactivo sin instalación de **puremacro**
# (JupyterLite + Pyodide WebAssembly): sin configurar entornos locales, sin
# cuentas y sin servidores externos. Ejecuta la celda siguiente una vez para
# cargar `puremacro` y consultar el manifiesto de compatibilidad (`manifest.json`).
#
# > **In English:** abre `00_start_here` para el índice completo en inglés.
# > Todos los cuadernos de exhibición (`00`–`76`), los 53 tutoriales de
# > *Modelos Dinámicos* y los 8 laboratorios de `Slides 1–8` están disponibles
# > en español (`_es`) y en inglés.

# %%
# %pip install puremacro
from __future__ import annotations

import json
from pathlib import Path

import puremacro as pm

print("puremacro", pm.__version__, "— Pyodide Lab 2.0 listo en el navegador")

_manifest_candidates = (
    Path("manifest.json"),
    Path(__file__).resolve().parent / "manifest.json" if "__file__" in globals() else Path("manifest.json"),
)
PLAYGROUND_MANIFEST_ES: dict = {}
for _cand in _manifest_candidates:
    if _cand.is_file():
        PLAYGROUND_MANIFEST_ES = json.loads(_cand.read_text(encoding="utf-8"))
        print(
            "Manifiesto cargado:",
            PLAYGROUND_MANIFEST_ES.get("summary", {}),
        )
        break

# %% [markdown]
# ## 1. Laboratorios Interactivos del Playground (`playground/`)
#
# - `00_start_here_es` / `00_start_here` — Lanzador bilingüe, catálogo completo y guía de persistencia `IDBFS`.
# - `01_workbench_demo` — Preflight de paneles (`preflight_panel`), mallas de sensibilidad LP, comparación de IRFs, escenarios arancelarios compuestos y diagnósticos de convergencia.
# - `02_fiscal_tariff_hank_lab` — Paquetes arancelarios compuestos (`CompositeTariffScenario`), cierres fiscales estructurales en HANK (`solve_hank_fiscal`) y evaluación CCE Mean-Group.
# - `03_dynamic_dynare_lab` — Dynare nativo en Python puro: perturbación podada de orden 3 (`Dynare3rdDR`), OccBin con 3 restricciones ($2^3=8$ regímenes), estimación PAC con tendencias, verosimilitud difusa exacta de Koopman–Durbin con raíces unitarias y auditoría local-vs-global `.mod` + `.pm` (`pm.load`).
#
# ## 2. Laboratorios Bilingües del Curso de Posgrado (`slides_labs/slide_01..08_{es,en}`)
#
# Laboratorios rápidos (`< 5 s`), 100 % nativos en NumPy/Pyodide para *Macroeconomía Avanzada* (`curso/` **Slides 1–8**, cero dependencias de `statsmodels` o `arch`):
#
# - `slides_labs/slide_01_es` (`slide_01_en`) — **Slides 1 (A1):** Contabilidad nacional, hechos de Kaldor, filtros cíclicos (Hamilton, HP, Baxter–King) y prueba de Mankiw–Shapiro sobre revisiones del PIB.
# - `slides_labs/slide_02_es` (`slide_02_en`) — **Slides 2 (A2):** Modelo neoclásico de crecimiento, contracción de Bellman, residuos de Euler y calibración de crecimiento balanceado.
# - `slides_labs/slide_03_es` (`slide_03_en`) — **Slides 3 (A3):** Riesgo, volatilidad condicional GARCH(1,1), regresiones cuantílicas Growth-at-Risk e incertidumbre narrativa en NumPy puro.
# - `slides_labs/slide_04_es` (`slide_04_en`) — **Slides 4 (A4):** Fluctuaciones económicas y modelo RBC a segundo orden, momentos teóricos y cuñas del ciclo.
# - `slides_labs/slide_05_es` (`slide_05_en`) — **Slides 5 (A5):** Identificación empírica de choques estructurales — SVAR, Proyecciones Locales de Jordà y conjuntos Anderson–Rubin robustos a instrumentos débiles.
# - `slides_labs/slide_06_es` (`slide_06_en`) — **Slides 6 (A6):** Mercados incompletos, agentes heterogéneos (Aiyagari/HANK), Gini de riqueza y PMgC de hogares restringidos.
# - `slides_labs/slide_07_es` (`slide_07_en`) — **Slides 7 (B1):** Costos convexos de ajuste de capital ($q$ de Tobin) y dinámica de Economía Pequeña y Abierta (SOE).
# - `slides_labs/slide_08_es` (`slide_08_en`) — **Slides 8 (B2):** Precios rígidos Nuevo Keynesiano con ZLB (OccBin), fricciones de búsqueda DMP (Hosios) y puente RANK-a-HANK.
#
# ## 3. Catálogo Completo de Cuadernos Bilingües (`00`–`76` + Especiales)
#
# Cada cuaderno cuenta con su versión en español (`_es`) e inglés. Consulta `manifest.json` para distinguir ejecución `browser_native` (`< 15 s` en WebAssembly) frente a `colab_offload_recommended`.
#
# - **Fundamentos y Novedades (`00`):** `00_whats_new_in_puremacro_2_0_es` · `00_whats_new_in_puremacro_3_0_es`
# - **Agentes Heterogéneos y Programación Dinámica (`01`–`05`, `21`–`23`, `31`, `44`, `51`–`56`, `67`, `74`):**
#   `01_wealth_inequality_es` · `02_aggregate_shocks_es` · `03_life_cycle_and_demographics_es` · `04_firm_dynamics_es` · `05_portfolios_and_preferences_es` · `21_dynare_vfi_dsl_es` · `22_continuous_time_hjb_es` · `23_aiyagari_endogenous_labor_es` · `31_sequence_space_hank_es` · `44_hank_sequence_space_bridge_es` · `51_continuous_projection_collocation_and_fem_es` · `52_continuous_transition_mit_shocks_es` · `53_exact_analytic_ift_gradients_es` · `54_deep_macro_pinns_high_dim_es` · `56_implicit_hjb_and_continuous_kfe_es` · `67_bewley_classics_replication_es` · `74_inequality_distributional_lp_and_hank_es`
# - **Macroeconometría Empírica, Causalidad y Pronóstico (`06`–`10`, `14`–`20`, `24`–`29`, `33`–`35`, `38`, `40`, `48`–`50`, `58`–`60`):**
#   `06_svar_identification_es` · `07_local_projections_es` · `08_garch_volatility_es` · `09_growth_at_risk_es` · `10_staggered_did_es` · `14_tax_multiplier_three_ways_es` · `15_lp_did_es` · `16_regime_girf_es` · `18_beveridge_curve_es` · `19_model_confidence_set_es` · `20_unit_roots_with_power_es` · `24_synthetic_control_es` · `25_frequency_connectedness_es` · `26_cycles_and_bandpass_es` · `27_garch_midas_macro_risk_es` · `28_weak_iv_anderson_rubin_es` · `29_synthetic_did_es` · `33_gdp_nowcasting_news_es` · `34_penalized_macro_forecasting_es` · `35_empirical_benchmark_replications_es` · `38_real_time_vintages_and_revisions_es` · `40_quarterly_national_accounts_es` · `48_applied_realtime_nowcasting_and_news_es` · `49_applied_macroprudential_gar_and_stress_es` · `50_applied_fiscal_multipliers_and_debt_sustainability_es` · `58_latin_america_realtime_macro_es` · `59_latam_realtime_nowcast_and_news_es` · `60_interactive_dml_irm_and_iv_es`
# - **Dynare Nativo, DSGE, OccBin y Política Óptima (`41`–`43`, `45`–`47`, `57`, `64`, `66`, `68`, `70`–`72`, `76`):**
#   `41_dynare_frontier_showcase_es` · `42_dsge_bayesian_estimation_and_diagnostics_es` · `43_dsge_nuts_and_analytic_gradients_es` · `45_dsge_discretion_dsge_var_and_news_shocks_es` · `46_dsge_particle_filtering_and_markov_switching_es` · `47_applied_central_bank_policy_suite_es` · `57_multiconstraint_occbin_and_dml_es` · `64_singularities_and_keller_pac_es` · `66_optimal_policy_cgg1999_replication_es` · `68_third_order_perturbation_trust_es` · `70_nonlinear_dsge_workflows_and_accuracy_es` · `71_frontier_macro_workflows_es` · `72_macro_v6_flagship_workflows_es` · `76_bilingual_macro_showcase_es`
# - **Comercio, Economía Espacial, Clima y Deuda Soberana (`32`, `36`, `55`, `61`–`63`, `65`, `73`, `75`):**
#   `32_climate_macro_dice_es` · `36_climate_sovereign_debt_risk_es` · `55_quantitative_spatial_and_trade_ge_es` · `61_quantitative_policy_simulators_es` · `62_flexible_trade_cge_es` · `63_trade_wars_and_nash_tariffs_es` · `65_gvc_cascades_and_welfare_decomposition_es` · `73_sovereign_debt_crises_and_restructuring_es` · `75_green_transition_networks_and_spatial_iam_es`
# - **Narrativa, Texto como Datos, Estudios Reproducibles y Validación (`11`–`13`, `30`, `37`, `39`, `69`, `investment_research_es`, `local_llm_uncertainty_es`):**
#   `11_narrative_uncertainty_es` · `12_validation_gallery_es` · `13_build_your_own_index_es` · `30_narrative_bursts_and_transcripts_es` · `37_central_bank_narrative_sentiment_es` · `39_multilingual_narrative_harvesting_es` · `69_reproducible_studies_es` · `investment_research_es` · `local_llm_uncertainty_es` *(en el navegador usa cartuchos `.pmz`/JSON de caché `qwen3-4b`; la inferencia viva corre en escritorio)*
# - **53 Tutoriales Bilingües de *Modelos Dinámicos* (`es/tutorials/` y `tutorials/`):**
#   `course_growth` .. `method_comparison` — tutoriales completos de DSGE local-a-global (`pm.dynare`, `pm.load`), DP declarativo, reformas de pensiones OLG y liquidez de hogares.
#
# ## 4. Persistencia en el Navegador (`IDBFS` para `.pmstudy` y `.pmz`) y Descarga a Google Colab
#
# - **Persistencia de archivos `.pmstudy` y cachés entre recargas (`IDBFS`):**
#   JupyterLite conserva en IndexedDB los archivos guardados en el árbol de trabajo del navegador, y en kernels Pyodide personalizados puedes montar explícitamente `IDBFS`:
#   ```python
#   # Montaje explícito opcional de IDBFS en workers Pyodide:
#   # import pyodide_js
#   # pyodide_js.FS.mkdirTree("/persist")
#   # pyodide_js.FS.mount(pyodide_js.FS.filesystems.IDBFS, {}, "/persist")
#   # pyodide_js.FS.syncfs(True, lambda err: None)   # restaurar desde IndexedDB
#   # ... guardar archivo .pmstudy o cartucho .pmz en /persist/ ...
#   # pyodide_js.FS.syncfs(False, lambda err: None)  # sincronizar a IndexedDB
#   ```
# - **Ejecución en la nube con 1 clic en Google Colab (`puremacro.runtime.colab`):**
#   Para los cuadernos clasificados como `colab_offload_recommended` (cadenas MCMC largas, NUTS, filtros de partículas), genera un cuaderno autocontenido para Colab con sincronización a Google Drive:

# %%
from puremacro.runtime.colab import colab_badge, generate_colab_notebook

insignia_colab = colab_badge(
    "jalonso1979/puremacro/blob/main/notebooks/42_dsge_bayesian_estimation_and_diagnostics_es.ipynb"
)
cuaderno_colab = generate_colab_notebook(
    "import puremacro as pm\nresult = pm.__version__",
    title="PureMacro Pyodide Lab 2.0 — Tarea en Google Colab",
    save_path=None,
    mount_drive=False,
)
assert cuaderno_colab["nbformat"] == 4 and len(cuaderno_colab["cells"]) >= 3
print("Puente a Google Colab verificado — insignia:", insignia_colab[:60] + "...")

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
# # puremacro in your browser (Pyodide Lab 2.0)
#
# Welcome to the zero-install **puremacro** browser laboratory (JupyterLite +
# Pyodide WebAssembly) — no local installation, no account, and no external
# server required. Run the cell below once to load `puremacro` and inspect
# the browser execution manifest (`manifest.json`).
#
# > **En español:** open `00_start_here_es` for the full Spanish index and
# > guide. Every showcase (`00`–`76`), every *Dynamic Models* tutorial, and
# > every `Slides 1–8` course lab ships in both English and Spanish (`_es`).

# %%
# %pip install puremacro
from __future__ import annotations

import json
from pathlib import Path

import puremacro as pm

print("puremacro", pm.__version__, "— Pyodide Lab 2.0 ready")

_manifest_candidates = (
    Path("manifest.json"),
    Path(__file__).resolve().parent / "manifest.json" if "__file__" in globals() else Path("manifest.json"),
)
PLAYGROUND_MANIFEST: dict = {}
for _cand in _manifest_candidates:
    if _cand.is_file():
        PLAYGROUND_MANIFEST = json.loads(_cand.read_text(encoding="utf-8"))
        print(
            "Manifest loaded:",
            PLAYGROUND_MANIFEST.get("summary", {}),
        )
        break

# %% [markdown]
# ## 1. Interactive Playground Labs (`playground/`)
#
# - `00_start_here` / `00_start_here_es` — Bilingual browser launcher, catalogue & persistence guide.
# - `01_workbench_demo` — Panel preflight (`preflight_panel`), LP lag/horizon sensitivity grids, IRF comparisons, composite tariff batches, and solver diagnostics.
# - `02_fiscal_tariff_hank_lab` — Composite tariff packages (`CompositeTariffScenario`), structural HANK fiscal closures (`solve_hank_fiscal`), and CCE Mean-Group panel LP scorecards.
# - `03_dynamic_dynare_lab` — Native pure-Python Dynare: Order-3 pruned perturbation (`Dynare3rdDR`), 3-constraint OccBin ($2^3=8$ regimes), PAC trend-component estimation, exact Koopman–Durbin diffuse unit-root Kalman likelihood, and `.mod` + `.pm` local-vs-global policy audit (`pm.load`).
#
# ## 2. Bilingual Graduate Course Companion Labs (`slides_labs/slide_01..08_{en,es}`)
#
# Fast (`< 5 s`), 100% pure-NumPy/Pyodide-native companion labs for *Advanced Macroeconomics* (`curso/` **Slides 1–8**, zero `statsmodels` or `arch` imports):
#
# - `slides_labs/slide_01_en` (`slide_01_es`) — **Slides 1 (A1):** National accounts, Kaldor growth facts, Hamilton/HP/Baxter–King cycle filters & Mankiw–Shapiro GDP revision tests.
# - `slides_labs/slide_02_en` (`slide_02_es`) — **Slides 2 (A2):** Neoclassical growth model, Bellman contraction, Euler residuals & balanced-growth calibration.
# - `slides_labs/slide_03_en` (`slide_03_es`) — **Slides 3 (A3):** Risk, GARCH(1,1) conditional volatility, Growth-at-Risk quantile regressions & pure-NumPy text uncertainty.
# - `slides_labs/slide_04_en` (`slide_04_es`) — **Slides 4 (A4):** Real Business Cycle (RBC) second-order perturbation, theoretical moments & business-cycle wedges.
# - `slides_labs/slide_05_en` (`slide_05_es`) — **Slides 5 (A5):** Structural shock identification — SVAR, Jordà Local Projections & weak-IV Anderson–Rubin sets.
# - `slides_labs/slide_06_en` (`slide_06_es`) — **Slides 6 (A6):** Incomplete markets, heterogeneous agents (Aiyagari/HANK), wealth Gini & hand-to-mouth MPCs.
# - `slides_labs/slide_07_en` (`slide_07_es`) — **Slides 7 (B1):** Tobin-$q$ capital adjustment costs & Small Open Economy (SOE) external-debt dynamics.
# - `slides_labs/slide_08_en` (`slide_08_es`) — **Slides 8 (B2):** Sticky-price New Keynesian OccBin ZLB, DMP Hosios search frictions & the RANK-to-HANK bridge.
#
# ## 3. Complete Bilingual Showcase Catalogue (`00`–`76` + Flagships)
#
# Every notebook below has an exact Spanish twin with the `_es` suffix (e.g. `76_bilingual_macro_showcase_es`). Check `manifest.json` for per-notebook `browser_native` (`< 15 s` in WASM) vs `colab_offload_recommended` classification.
#
# - **Foundations & What's New (`00`):** `00_whats_new_in_puremacro_2_0` · `00_whats_new_in_puremacro_3_0`
# - **Heterogeneous-Agent & Dynamic Programming (`01`–`05`, `21`–`23`, `31`, `44`, `51`–`56`, `67`, `74`):**
#   `01_wealth_inequality` · `02_aggregate_shocks` · `03_life_cycle_and_demographics` · `04_firm_dynamics` · `05_portfolios_and_preferences` · `21_dynare_vfi_dsl` · `22_continuous_time_hjb` · `23_aiyagari_endogenous_labor` · `31_sequence_space_hank` · `44_hank_sequence_space_bridge` · `51_continuous_projection_collocation_and_fem` · `52_continuous_transition_mit_shocks` · `53_exact_analytic_ift_gradients` · `54_deep_macro_pinns_high_dim` · `56_implicit_hjb_and_continuous_kfe` · `67_bewley_classics_replication` · `74_inequality_distributional_lp_and_hank`
# - **Empirical Macroeconometrics, Causal & Forecasting (`06`–`10`, `14`–`20`, `24`–`29`, `33`–`35`, `38`, `40`, `48`–`50`, `58`–`60`):**
#   `06_svar_identification` · `07_local_projections` · `08_garch_volatility` · `09_growth_at_risk` · `10_staggered_did` · `14_tax_multiplier_three_ways` · `15_lp_did` · `16_regime_girf` · `18_beveridge_curve` · `19_model_confidence_set` · `20_unit_roots_with_power` · `24_synthetic_control` · `25_frequency_connectedness` · `26_cycles_and_bandpass` · `27_garch_midas_macro_risk` · `28_weak_iv_anderson_rubin` · `29_synthetic_did` · `33_gdp_nowcasting_news` · `34_penalized_macro_forecasting` · `35_empirical_benchmark_replications` · `38_real_time_vintages_and_revisions` · `40_quarterly_national_accounts` · `48_applied_realtime_nowcasting_and_news` · `49_applied_macroprudential_gar_and_stress` · `50_applied_fiscal_multipliers_and_debt_sustainability` · `58_latin_america_realtime_macro` · `59_latam_realtime_nowcast_and_news` · `60_interactive_dml_irm_and_iv`
# - **Native Dynare, DSGE, OccBin & Optimal Policy (`41`–`43`, `45`–`47`, `57`, `64`, `66`, `68`, `70`–`72`, `76`):**
#   `41_dynare_frontier_showcase` · `42_dsge_bayesian_estimation_and_diagnostics` · `43_dsge_nuts_and_analytic_gradients` · `45_dsge_discretion_dsge_var_and_news_shocks` · `46_dsge_particle_filtering_and_markov_switching` · `47_applied_central_bank_policy_suite` · `57_multiconstraint_occbin_and_dml` · `64_singularities_and_keller_pac` · `66_optimal_policy_cgg1999_replication` · `68_third_order_perturbation_trust` · `70_nonlinear_dsge_workflows_and_accuracy` · `71_frontier_macro_workflows` · `72_macro_v6_flagship_workflows` · `76_bilingual_macro_showcase`
# - **Trade, Spatial, Climate & Sovereign Debt (`32`, `36`, `55`, `61`–`63`, `65`, `73`, `75`):**
#   `32_climate_macro_dice` · `36_climate_sovereign_debt_risk` · `55_quantitative_spatial_and_trade_ge` · `61_quantitative_policy_simulators` · `62_flexible_trade_cge` · `63_trade_wars_and_nash_tariffs` · `65_gvc_cascades_and_welfare_decomposition` · `73_sovereign_debt_crises_and_restructuring` · `75_green_transition_networks_and_spatial_iam`
# - **Narrative, Text-as-Data, Reproducible Studies & Validation (`11`–`13`, `30`, `37`, `39`, `69`, `investment_research`, `local_llm_uncertainty`):**
#   `11_narrative_uncertainty` · `12_validation_gallery` · `13_build_your_own_index` · `30_narrative_bursts_and_transcripts` · `37_central_bank_narrative_sentiment` · `39_multilingual_narrative_harvesting` · `69_reproducible_studies` · `investment_research` · `local_llm_uncertainty` *(browser uses shipped `.pmz`/JSON `qwen3-4b` completion cache; live local inference runs on desktop)*
# - **53 Bilingual *Dynamic Models* Tutorials (`tutorials/` & `es/tutorials/`):**
#   `course_growth` .. `method_comparison` — full local-to-global DSGE (`pm.dynare`, `pm.load`), declarative DP, OLG/pension reform, and household liquidity tutorials.
#
# ## 4. Browser Persistence (`IDBFS` for `.pmstudy` & `.pmz` Cartridges) and 1-Click Colab Offload
#
# - **Persisting `.pmstudy` and cache files across browser reloads (`IDBFS`):**
#   JupyterLite mounts browser IndexedDB storage automatically for files saved in the JupyterLite workspace tree, and inside raw Pyodide kernels you can mount an explicit persistent directory via Emscripten `IDBFS`:
#   ```python
#   # Optional explicit IDBFS mount in custom Pyodide workers:
#   # import js, pyodide_js
#   # pyodide_js.FS.mkdirTree("/persist")
#   # pyodide_js.FS.mount(pyodide_js.FS.filesystems.IDBFS, {}, "/persist")
#   # pyodide_js.FS.syncfs(True, lambda err: None)   # hydrate from IndexedDB
#   # ... save your .pmstudy or .pmz cartridge under /persist/ ...
#   # pyodide_js.FS.syncfs(False, lambda err: None)  # flush back to IndexedDB
#   ```
# - **Offloading heavy MCMC / bootstrap / particle-filter runs to Google Colab:**
#   Notebooks tagged `colab_offload_recommended` in `manifest.json` can generate a self-contained Colab notebook (with embedded `.pmz` payloads and Drive sync) in one call via `puremacro.runtime.colab`:

# %%
from puremacro.runtime.colab import colab_badge, generate_colab_notebook

sample_badge = colab_badge(
    "jalonso1979/puremacro/blob/main/notebooks/42_dsge_bayesian_estimation_and_diagnostics.ipynb"
)
sample_colab_nb = generate_colab_notebook(
    "import puremacro as pm\nresult = pm.__version__",
    title="PureMacro Pyodide Lab 2.0 Cloud Offload Check",
    save_path=None,
    mount_drive=False,
)
assert sample_colab_nb["nbformat"] == 4 and len(sample_colab_nb["cells"]) >= 3
print("Colab offload bridge ready — badge:", sample_badge[:60] + "...")

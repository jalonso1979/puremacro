> 🇬🇧 [English](../examples_gallery.md) · 🇪🇸 Español

# Galería de ejemplos de puremacro

Generado: 2026-12-23T06:09:20Z

PASS indica que el ejemplo se ejecutó. Algunos ejemplos usan datos de respaldo. Los informes se generan en carpetas temporales. El informe soberano usa una malla de 61 × 11, 5.000 periodos y dos semillas para probar la ejecución. Consulte el [estudio de mallas](brief_sovereign_risk.md) para evaluar la precisión.

| Estado | Cantidad |
|---|---|
| PASS | 102 |
| SKIP | 7 |
| FAIL | 1 |

## FAIL (1)

### romer_romer_2010_replication

- **Descripción:** Original-data Romer–Romer (2010) baseline and independent evidence.
- **Estado:** FAIL
- **Motivo:** Only t_h10 failed. RR2010 baseline: FAIL; h10=-3.08081276, t=-3.52499608
- **Tiempo de ejecución:** 1.626 s
- **Última ejecución:** 2026-12-23T06:05:14Z
- **Figuras:** ninguna

## PASS (102)

### anderson_rubin_weak_iv_demo

- **Descripción:** Weak-instrument-robust Anderson-Rubin inference for local projections (LP-IV).
- **Estado:** PASS
- **Tiempo de ejecución:** 3.848 s
- **Última ejecución:** 2026-12-23T05:59:37Z
- **Figuras:**
  - `../puremacro/examples/output/anderson_rubin_weak_iv_demo.png`

### bandpass_cycles_comparison

- **Descripción:** Business cycle filtering comparison: Baxter-King, Christiano-Fitzgerald, Beveridge-Nelson & Hamilton.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.343 s
- **Última ejecución:** 2026-12-23T05:59:39Z
- **Figuras:**
  - `../puremacro/examples/output/bandpass_cycles_comparison.png`

### berkowitz_demo

- **Descripción:** Berkowitz (2001) joint LR test: a more powerful PIT diagnostic.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.843 s
- **Última ejecución:** 2026-12-23T05:59:40Z
- **Figuras:** ninguna

### bvar_fan_chart

- **Descripción:** Density forecast (fan chart) from a Minnesota-prior BVAR via Gibbs.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.326 s
- **Última ejecución:** 2026-12-23T05:59:42Z
- **Figuras:**
  - `../puremacro/examples/output/bvar_fan_chart.png`

### central_bank_narrative_sentiment

- **Descripción:** Central Bank Narrative Sentiment & Monetary Policy Transmission.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.832 s
- **Última ejecución:** 2026-12-23T05:59:45Z
- **Figuras:**
  - `../puremacro/examples/output/central_bank_narrative_sentiment.png`

### climate_dice_simulation

- **Descripción:** DICE Climate-Macroeconomic Simulation & Policy Analysis.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.861 s
- **Última ejecución:** 2026-12-23T05:59:47Z
- **Figuras:**
  - `../puremacro/examples/output/climate_dice_simulation.png`

### climate_sovereign_debt_risk

- **Descripción:** Climate Transition Risk and Sovereign Debt Sustainability.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.634 s
- **Última ejecución:** 2026-12-23T05:59:49Z
- **Figuras:**
  - `../puremacro/examples/output/climate_sovereign_debt_risk.png`

### cointegration_johansen

- **Descripción:** Engle-Granger and Johansen cointegration on a 3-variable simulated system.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.949 s
- **Última ejecución:** 2026-12-23T05:59:50Z
- **Figuras:** ninguna

### dcc_volatility

- **Descripción:** Engle (2002) DCC: time-varying correlations among three return series.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.078 s
- **Última ejecución:** 2026-12-23T05:59:52Z
- **Figuras:**
  - `../puremacro/examples/output/dcc_volatility.png`

### dfm_bai_ng

- **Descripción:** High-dimensional dynamic factor model: Bai-Ng IC + PCA factors.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.606 s
- **Última ejecución:** 2026-12-23T05:59:52Z
- **Figuras:**
  - `../puremacro/examples/output/dfm_bai_ng.png`

### dfm_nowcast_kalman

- **Descripción:** Single-factor dynamic factor model via the Kalman filter.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.567 s
- **Última ejecución:** 2026-12-23T05:59:53Z
- **Figuras:**
  - `../puremacro/examples/output/dfm_nowcast_kalman.png`

### did_callaway_santanna_demo

- **Descripción:** Callaway-Sant'Anna + Sun-Abraham staggered DiD demo.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.054 s
- **Última ejecución:** 2026-12-23T05:59:54Z
- **Figuras:** ninguna

### diebold_yilmaz_spillover

- **Descripción:** Diebold-Yilmaz (2012) volatility-spillover index on a synthetic 4-variable VAR.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.946 s
- **Última ejecución:** 2026-12-23T05:59:55Z
- **Figuras:** ninguna

### distributional_trade_ge

- **Descripción:** Synthetic GE tariff experiment with synthetic household groups.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.314 s
- **Última ejecución:** 2026-12-23T05:59:56Z
- **Figuras:** ninguna

### dsge_ar1_demo

- **Descripción:** Toy AR(1) state-space — demonstrates puremacro.dsge.estimate_dsge.
- **Estado:** PASS
- **Tiempo de ejecución:** 41.982 s
- **Última ejecución:** 2026-12-23T06:00:38Z
- **Figuras:** ninguna

### dsge_markov_switching

- **Descripción:** Markov-Switching DSGE Perturbation: Monetary Policy Regimes & Analytical GIRFs.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.587 s
- **Última ejecución:** 2026-12-23T06:00:40Z
- **Figuras:**
  - `../puremacro/examples/output/dsge_markov_switching.png`

### dsge_news_shocks

- **Descripción:** DSGE News & Anticipated Shocks Engine: State Augmentation & Variance Decomposition.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.781 s
- **Última ejecución:** 2026-12-23T06:00:42Z
- **Figuras:**
  - `../puremacro/examples/output/dsge_news_shocks.png`

### dsge_nk_sketchpad

- **Descripción:** Three-equation New Keynesian model, written as equations rather than matrices.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.051 s
- **Última ejecución:** 2026-12-23T06:00:43Z
- **Figuras:** ninguna

### dsge_nuts_estimation

- **Descripción:** Bayesian DSGE Estimation via No-U-Turn Sampler (NUTS) Hamiltonian Monte Carlo.
- **Estado:** PASS
- **Tiempo de ejecución:** 30.394 s
- **Última ejecución:** 2026-12-23T06:01:13Z
- **Figuras:**
  - `../puremacro/examples/output/dsge_nuts_autocorr.png`
  - `../puremacro/examples/output/dsge_nuts_estimation.png`
  - `../puremacro/examples/output/dsge_nuts_posterior.png`
  - `../puremacro/examples/output/dsge_nuts_trace.png`

### dsge_optimal_discretion

- **Descripción:** Optimal Monetary Policy: Markov-Perfect Discretion vs LQ Commitment.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.454 s
- **Última ejecución:** 2026-12-23T06:01:15Z
- **Figuras:**
  - `../puremacro/examples/output/dsge_optimal_discretion.png`

### dsge_particle_filter_sv

- **Descripción:** Nonlinear DSGE Particle Filtering with Stochastic Volatility (BPF vs Constant Baseline).
- **Estado:** PASS
- **Tiempo de ejecución:** 1.796 s
- **Última ejecución:** 2026-12-23T06:01:16Z
- **Figuras:**
  - `../puremacro/examples/output/dsge_particle_filter_sv.png`

### dsge_rbc_klein

- **Descripción:** Linearised RBC model solved with the Klein (2000) QZ method.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.417 s
- **Última ejecución:** 2026-12-23T06:01:18Z
- **Figuras:**
  - `../puremacro/examples/output/dsge_rbc_klein.png`

### dsge_var_estimation

- **Descripción:** DSGE-VAR Hybrid Estimation & Marginal Data Density Optimization.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.908 s
- **Última ejecución:** 2026-12-23T06:01:20Z
- **Figuras:**
  - `../puremacro/examples/output/dsge_var_estimation.png`

### dsge_workbench

- **Descripción:** Saved DSGE experiments with an independently known AR(1) response.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.282 s
- **Última ejecución:** 2026-12-23T06:01:21Z
- **Figuras:** ninguna

### empirical_benchmark_replications

- **Descripción:** Empirical Benchmark Replications: Galí (1999) & Mertens-Ravn (2013).
- **Estado:** PASS
- **Tiempo de ejecución:** 2.267 s
- **Última ejecución:** 2026-12-23T06:01:23Z
- **Figuras:**
  - `../puremacro/examples/output/empirical_benchmark_replications.png`

### equilibrium_branches

- **Descripción:** Trace a stylized fixed-saving growth model and independently check its folds.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.55 s
- **Última ejecución:** 2026-12-23T06:01:25Z
- **Figuras:** ninguna

### equilibrium_linearization

- **Descripción:** Run shared derivatives: python -m puremacro.examples.equilibrium_linearization --output /tmp/equilibrium-derivatives.
- **Estado:** PASS
- **Tiempo de ejecución:** 3.107 s
- **Última ejecución:** 2026-12-23T06:01:28Z
- **Figuras:** ninguna

### exact_diffuse_kalman

- **Descripción:** Exact-diffuse Kalman initialisation (Koopman-Durbin 2003).
- **Estado:** PASS
- **Tiempo de ejecución:** 0.389 s
- **Última ejecución:** 2026-12-23T06:01:28Z
- **Figuras:**
  - `../puremacro/examples/output/exact_diffuse_kalman.png`

### fetch_fred_demo

- **Descripción:** Live FRED fetch + LP + markdown report — full pipeline.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.898 s
- **Última ejecución:** 2026-12-23T06:01:30Z
- **Figuras:**
  - `../puremacro/examples/output/fetch_fred_demo.png`

### first_brief_fiscal

- **Descripción:** Fiscal policy brief: the US government spending multiplier at two and four years, with and without slack, on Ramey and Zubairy's historical data.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.559 s
- **Última ejecución:** 2026-12-23T06:01:32Z
- **Figuras:** ninguna

### first_brief_sovereign

- **Descripción:** Sovereign-risk policy brief: reentry, income volatility and persistence.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.306 s
- **Última ejecución:** 2026-12-23T06:01:33Z
- **Figuras:** ninguna

### first_brief_tariffs

- **Descripción:** Your first policy brief: a 10% US tariff across all modeled Chinese sectors on the bundled OECD ICIO 2019 table, national EV with its price / factor-income / fiscal split, and synthetic household g...
- **Estado:** PASS
- **Tiempo de ejecución:** 10.337 s
- **Última ejecución:** 2026-12-23T06:01:43Z
- **Figuras:** ninguna

### fm_ols_dols_demo

- **Descripción:** Phillips-Hansen FM-OLS and Stock-Watson DOLS vs naive OLS on a known cointegrating DGP.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.23 s
- **Última ejecución:** 2026-12-23T06:01:45Z
- **Figuras:**
  - `../puremacro/examples/output/fm_ols_dols.png`

### forecast_density_eval

- **Descripción:** Density-forecast evaluation: PIT, CRPS, KLIC for two competing models.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.209 s
- **Última ejecución:** 2026-12-23T06:01:46Z
- **Figuras:**
  - `../puremacro/examples/output/forecast_density_eval.png`

### gali_1999_hours

- **Descripción:** Gali (1999 AER) technology shocks and the hours debate — BQ long-run SVAR on real US data.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.787 s
- **Última ejecución:** 2026-12-23T06:01:48Z
- **Figuras:**
  - `../puremacro/examples/output/gali_1999_hours.png`

### garch_midas_macro_volatility

- **Descripción:** GARCH-MIDAS mixed-frequency volatility model (Engle, Ghysels & Sohn 2013).
- **Estado:** PASS
- **Tiempo de ejecución:** 1.51 s
- **Última ejecución:** 2026-12-23T06:01:49Z
- **Figuras:**
  - `../puremacro/examples/output/garch_midas_macro_volatility.png`

### gfevd_spillover

- **Descripción:** Diebold-Yilmaz spillover with GFEVD: order-invariance demo.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.955 s
- **Última ejecución:** 2026-12-23T06:01:50Z
- **Figuras:** ninguna

### gk_robust_from_gibbs

- **Descripción:** Posterior-aware sign-restriction bands: Giacomini-Kitagawa 2021 fed by ``minnesota_gibbs`` posterior draws.
- **Estado:** PASS
- **Tiempo de ejecución:** 4.414 s
- **Última ejecución:** 2026-12-23T06:01:55Z
- **Figuras:**
  - `../puremacro/examples/output/gk_robust_from_gibbs.png`

### gk_robust_signs

- **Descripción:** Giacomini-Kitagawa (2021) robust bands vs RWZ posterior bands on a sign-restricted SVAR.
- **Estado:** PASS
- **Tiempo de ejecución:** 3.031 s
- **Última ejecución:** 2026-12-23T06:01:58Z
- **Figuras:**
  - `../puremacro/examples/output/gk_robust_signs.png`

### global_fiscal_stance

- **Descripción:** Global fiscal stance — sum of signed narrative magnitudes across the homogeneous IV panel, per quarter.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.839 s
- **Última ejecución:** 2026-12-23T06:01:58Z
- **Figuras:**
  - `../puremacro/examples/output/global_fiscal_stance.csv`
  - `../puremacro/examples/output/global_fiscal_stance.png`

### glp_lambda_search

- **Descripción:** Empirical-Bayes hyperparameter search for a Minnesota BVAR (Giannone-Lenza-Primiceri 2015, simplified).
- **Estado:** PASS
- **Tiempo de ejecución:** 1.612 s
- **Última ejecución:** 2026-12-23T06:02:00Z
- **Figuras:**
  - `../puremacro/examples/output/glp_lambda_search.png`

### hank_sequence_space

- **Descripción:** Sequence-Space HANK Model Simulation & Multiplier Decomposition.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.192 s
- **Última ejecución:** 2026-12-23T06:02:03Z
- **Figuras:**
  - `../puremacro/examples/output/hank_sequence_space.png`

### hank_sequence_space_bridge

- **Descripción:** Heterogeneous-Agent New Keynesian (HANK) Sequence-Space Bridge (.mod).
- **Estado:** PASS
- **Tiempo de ejecución:** 2.262 s
- **Última ejecución:** 2026-12-23T06:02:05Z
- **Figuras:**
  - `../puremacro/examples/output/hank_sequence_space_bridge.png`

### har_realized_vol

- **Descripción:** Corsi (2009) HAR-RV regression on simulated intra-day returns.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.52 s
- **Última ejecución:** 2026-12-23T06:02:06Z
- **Figuras:**
  - `../puremacro/examples/output/har_realized_vol.png`

### heterogeneous_expectations

- **Descripción:** Dated Gaussian news and present-value New Keynesian forecasts.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.495 s
- **Última ejecución:** 2026-12-23T06:02:09Z
- **Figuras:** ninguna

### hfi_gertler_karadi

- **Descripción:** HFI monetary-policy shock: synthetic Gertler-Karadi 2015-style pipeline.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.893 s
- **Última ejecución:** 2026-12-23T06:02:11Z
- **Figuras:**
  - `../puremacro/examples/output/hfi_gertler_karadi.png`

### household_trade_policy

- **Descripción:** ENIGH 2022: food-price exposure and explicitly financed compensation.
- **Estado:** PASS
- **Tiempo de ejecución:** 29.2 s
- **Última ejecución:** 2026-12-23T06:02:40Z
- **Figuras:** ninguna

### identification_robust_sets

- **Descripción:** Disconnected structural confidence sets and a grid that misses them.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.655 s
- **Última ejecución:** 2026-12-23T06:02:42Z
- **Figuras:** ninguna

### kilian_2009_oil

- **Descripción:** Kilian (2009 AER) "Not All Oil Price Shocks Are Alike" — recursive oil-market VAR with historical decomposition.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.897 s
- **Última ejecución:** 2026-12-23T06:02:45Z
- **Figuras:**
  - `../puremacro/examples/output/kilian_2009_oil.png`

### la_lp_pmw_demo

- **Descripción:** Lag-augmented LP (Montiel Olea & Plagborg-Møller 2021) vs Newey-West Jordà LP.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.614 s
- **Última ejecución:** 2026-12-23T06:02:46Z
- **Figuras:**
  - `../puremacro/examples/output/la_lp_pmw.png`

### labor_flows_demo

- **Descripción:** Labor-force transitions demo using the Shimer 2-state fallback.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.425 s
- **Última ejecución:** 2026-12-23T06:02:47Z
- **Figuras:** ninguna

### lp_asymmetric_tenreyro

- **Descripción:** Tenreyro-Thwaites (2016)-style asymmetric local projection on synthetic data.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.079 s
- **Última ejecución:** 2026-12-23T06:02:48Z
- **Figuras:** ninguna

### lp_smooth_demo

- **Descripción:** Barnichon-Brownlees (2019) smoothed local projections on synthetic data.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.379 s
- **Última ejecución:** 2026-12-23T06:02:50Z
- **Figuras:** ninguna

### lwui_wage_demo

- **Descripción:** LWUI-wage demo: labor x uncertainty x wage triple co-occurrence.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.879 s
- **Última ejecución:** 2026-12-23T06:02:52Z
- **Figuras:** ninguna

### mcmc_diagnostics

- **Descripción:** MCMC convergence diagnostics on a real Gibbs sampler.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.682 s
- **Última ejecución:** 2026-12-23T06:02:54Z
- **Figuras:**
  - `../puremacro/examples/output/mcmc_diagnostics.png`

### midas_quarterly_monthly

- **Descripción:** MIDAS nowcasting: quarterly y on monthly x.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.493 s
- **Última ejecución:** 2026-12-23T06:02:55Z
- **Figuras:**
  - `../puremacro/examples/output/midas_quarterly_monthly.png`

### mle_sandwich_demo

- **Descripción:** Bring-your-own-likelihood: Student-t MLE with sandwich SE.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.072 s
- **Última ejecución:** 2026-12-23T06:02:56Z
- **Figuras:** ninguna

### ms_var_business_cycle

- **Descripción:** Two-regime MSIH MS-VAR for a recession dating exercise.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.835 s
- **Última ejecución:** 2026-12-23T06:02:58Z
- **Figuras:**
  - `../puremacro/examples/output/ms_var_business_cycle.png`

### narrative_bursts_and_transcripts

- **Descripción:** Narrative Macroeconomics: Transcripts, Dynamic Topics, Burst Anomalies, and SVARs.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.169 s
- **Última ejecución:** 2026-12-23T06:03:00Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_bursts_and_transcripts.png`

### narrative_custom_corpus

- **Descripción:** Custom-corpus pipeline (workflow A): user-supplied texts → keyword scoring → quarterly IV → diagnostics. No network, no LLM.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.686 s
- **Última ejecución:** 2026-12-23T06:03:02Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_custom_corpus.png`

### narrative_g7_panel

- **Descripción:** G7 narrative-instrument panel demo.
- **Estado:** PASS
- **Tiempo de ejecución:** 35.54 s
- **Última ejecución:** 2026-12-23T06:03:38Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_g7_panel.png`

### narrative_homogeneous_panel

- **Descripción:** Build the homogeneous cross-country fiscal-narrative-IV panel.
- **Estado:** PASS
- **Tiempo de ejecución:** 4.025 s
- **Última ejecución:** 2026-12-23T06:03:42Z
- **Figuras:**
  - `../puremacro/examples/output/homogeneous_panel.png`
  - `../puremacro/examples/output/narrative_iv_panel_consumption.csv`
  - `../puremacro/examples/output/narrative_iv_panel_dedup_audit.csv`
  - `../puremacro/examples/output/narrative_iv_panel_investment.csv`
  - `../puremacro/examples/output/narrative_iv_panel_long.csv`
  - `../puremacro/examples/output/narrative_iv_panel_quarterly.csv`

### narrative_indices_demo

- **Descripción:** Narrative indices demo — assembles all six indices from a synthetic in-process corpus and prints summary statistics.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.168 s
- **Última ejecución:** 2026-12-23T06:03:43Z
- **Figuras:** ninguna

### narrative_llm_pipeline

- **Descripción:** End-to-end LLM pipeline (workflow C): a small corpus → LLM scoring → ``NarrativeInstrument``.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.177 s
- **Última ejecución:** 2026-12-23T06:03:44Z
- **Figuras:** ninguna

### narrative_local_llm

- **Descripción:** Run puremacro's narrative LLM features for FREE on a local model.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.191 s
- **Última ejecución:** 2026-12-23T06:03:45Z
- **Figuras:** ninguna

### narrative_multilingual_live

- **Descripción:** Live multilingual fetch + IMF Article-IV + Google News across the G7 countries plus the IMF and ECB.
- **Estado:** PASS
- **Tiempo de ejecución:** 64.007 s
- **Última ejecución:** 2026-12-23T06:04:49Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_multilingual_live.png`

### narrative_ramey_2011

- **Descripción:** Replication-layer demo (workflow B): Ramey (2011) defense-news narrative instrument → ``proxy_svar`` on a small US-style VAR → spending-multiplier-style IRF.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.27 s
- **Última ejecución:** 2026-12-23T06:04:52Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_ramey_2011.png`

### narrative_romer_romer_2010

- **Descripción:** Replication-layer demo (workflow B): Romer-Romer (2010) US tax narrative shocks → comparison against the Ramey defense-news series.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.873 s
- **Última ejecución:** 2026-12-23T06:04:54Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_rr_vs_ramey.png`

### narrative_sign_adrr

- **Descripción:** Narrative sign restrictions (Antolín-Díaz & Rubio-Ramírez 2018) — the October 1979 Volcker episode as an identification input.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.438 s
- **Última ejecución:** 2026-12-23T06:04:56Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_sign_adrr.png`

### narrative_us_canonical_compare

- **Descripción:** Link a user's US narrative-instrument series to the canonical published instruments: Ramey (2011) defense news, Romer-Romer (2010) exogenous tax, Mertens-Ravn (2013) unanticipated tax.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.04 s
- **Última ejecución:** 2026-12-23T06:04:58Z
- **Figuras:**
  - `../puremacro/examples/output/narrative_us_canonical_compare.png`

### non_gaussian_svar

- **Descripción:** SVAR identification by non-Gaussianity (Lanne-Meitz-Saikkonen 2017).
- **Estado:** PASS
- **Tiempo de ejecución:** 1.651 s
- **Última ejecución:** 2026-12-23T06:05:00Z
- **Figuras:**
  - `../puremacro/examples/output/non_gaussian_svar.png`

### nowcasting_gdp_news

- **Descripción:** Mixed-Frequency GDP Nowcasting & News Decomposition.
- **Estado:** PASS
- **Tiempo de ejecución:** 3.457 s
- **Última ejecución:** 2026-12-23T06:05:04Z
- **Figuras:**
  - `../puremacro/examples/output/nowcasting_gdp_news.png`

### penalized_macro_forecasting

- **Descripción:** High-Dimensional Penalized Macroeconomic Forecasting.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.886 s
- **Última ejecución:** 2026-12-23T06:05:05Z
- **Figuras:**
  - `../puremacro/examples/output/penalized_macro_forecasting.png`

### posterior_predictive_fan

- **Descripción:** Posterior-predictive fan chart from BVAR Gibbs draws.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.662 s
- **Última ejecución:** 2026-12-23T06:05:07Z
- **Figuras:**
  - `../puremacro/examples/output/posterior_predictive_fan.png`

### ramey_zubairy_2018_multipliers

- **Descripción:** Ramey-Zubairy (2018 JPE) spending multipliers — LP-IV with military news shocks on 126 years of US data.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.013 s
- **Última ejecución:** 2026-12-23T06:05:09Z
- **Figuras:**
  - `../puremacro/examples/output/ramey_zubairy_2018_multipliers.png`

### regime_workflow

- **Descripción:** End-to-end regime workflow: Bai-Perron breaks → regime indicator → regime-conditional LP.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.423 s
- **Última ejecución:** 2026-12-23T06:05:12Z
- **Figuras:**
  - `../puremacro/examples/output/regime_workflow.png`

### report_workflow

- **Descripción:** Render LP and IRF results as Markdown / LaTeX tables ready to drop into a paper or a Quarto / Jupyter notebook on iPad.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.199 s
- **Última ejecución:** 2026-12-23T06:05:13Z
- **Figuras:** ninguna

### scf_aiyagari

- **Descripción:** Aiyagari (1994) calibrated to the Survey of Consumer Finances.
- **Estado:** PASS
- **Tiempo de ejecución:** 47.447 s
- **Última ejecución:** 2026-12-23T06:06:02Z
- **Figuras:** ninguna

### shock_atlas_demo

- **Descripción:** Shock-atlas registry demo.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.055 s
- **Última ejecución:** 2026-12-23T06:06:04Z
- **Figuras:** ninguna

### sigma_decomposition

- **Descripción:** SigmaObject volatility decomposition — Python equivalent of ``MASTER_VolatilityDecomposition_Labor.m``.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.368 s
- **Última ejecución:** 2026-12-23T06:06:05Z
- **Figuras:** ninguna

### sign_restrictions_uhlig

- **Descripción:** Uhlig (2005)-style sign-restricted SVAR on a synthetic 3-variable DGP.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.196 s
- **Última ejecución:** 2026-12-23T06:06:07Z
- **Figuras:** ninguna

### simulation_aware_smm

- **Descripción:** Simulation uncertainty in a Gaussian mean fit, with AR(1)/Markov checks.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.37 s
- **Última ejecución:** 2026-12-23T06:06:08Z
- **Figuras:** ninguna

### sovereign_adaptation

- **Descripción:** Synthetic adaptation/debt choices, joint grid refinement and domain checks.
- **Estado:** PASS
- **Tiempo de ejecución:** 11.776 s
- **Última ejecución:** 2026-12-23T06:06:20Z
- **Figuras:** ninguna

### sovereign_banking

- **Descripción:** Synthetic three-date sovereign-bank equilibria and separately labelled stress.
- **Estado:** PASS
- **Tiempo de ejecución:** 4.25 s
- **Última ejecución:** 2026-12-23T06:06:24Z
- **Figuras:** ninguna

### sovereign_own_data_brief

- **Descripción:** Own-data sovereign default risk, fiscal reaction, and stochastic DSA brief.
- **Estado:** PASS
- **Tiempo de ejecución:** 3.024 s
- **Última ejecución:** 2026-12-23T06:06:27Z
- **Figuras:** ninguna

### spectral_business_cycle

- **Descripción:** Spectral analysis of a synthetic business-cycle-style series.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.469 s
- **Última ejecución:** 2026-12-23T06:06:27Z
- **Figuras:**
  - `../puremacro/examples/output/spectral_business_cycle.png`

### structural_irf_matching

- **Descripción:** Empirical LPs -> joint sampling covariance -> a three-equation NK model.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.166 s
- **Última ejecución:** 2026-12-23T06:06:30Z
- **Figuras:** ninguna

### study_workflows

- **Descripción:** Three offline workflow templates with recorded assumptions and inputs.
- **Estado:** PASS
- **Tiempo de ejecución:** 2.014 s
- **Última ejecución:** 2026-12-23T06:06:32Z
- **Figuras:** ninguna

### svariv_mertens_ravn

- **Descripción:** Mertens-Ravn (2013)-style proxy-SVAR replication on synthetic data.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.489 s
- **Última ejecución:** 2026-12-23T06:06:33Z
- **Figuras:**
  - `../puremacro/examples/output/svariv_mertens_ravn_irf.png`

### synthetic_control_demo

- **Descripción:** Synthetic control on a simulated treatment.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.022 s
- **Última ejecución:** 2026-12-23T06:06:34Z
- **Figuras:**
  - `../puremacro/examples/output/synthetic_control.png`

### synthetic_did_california_prop99

- **Descripción:** Synthetic Difference-in-Differences causal policy evaluation (Arkhangelsky et al. 2021).
- **Estado:** PASS
- **Tiempo de ejecución:** 1.909 s
- **Última ejecución:** 2026-12-23T06:06:36Z
- **Figuras:**
  - `../puremacro/examples/output/synthetic_did_prop99.png`

### tariff_composite_lab

- **Descripción:** Comparative composite tariff and household distributional policy lab.
- **Estado:** PASS
- **Tiempo de ejecución:** 35.62 s
- **Última ejecución:** 2026-12-23T06:07:12Z
- **Figuras:** ninguna

### trade_adjustment_households

- **Descripción:** Conditional supplier adjustment linked to observed ENIGH household baskets.
- **Estado:** PASS
- **Tiempo de ejecución:** 14.161 s
- **Última ejecución:** 2026-12-23T06:07:26Z
- **Figuras:** ninguna

### trade_reallocation

- **Descripción:** Illustrative joint trade transition with three real adjustment costs.
- **Estado:** PASS
- **Tiempo de ejecución:** 13.341 s
- **Última ejecución:** 2026-12-23T06:07:39Z
- **Figuras:** ninguna

### tvar_threshold_demo

- **Descripción:** Self-exciting threshold VAR: regime-dependent dynamics.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.986 s
- **Última ejecución:** 2026-12-23T06:07:41Z
- **Figuras:**
  - `../puremacro/examples/output/tvar_threshold.png`

### tvecm_demo

- **Descripción:** Threshold cointegration / TVECM demo.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.565 s
- **Última ejecución:** 2026-12-23T06:07:43Z
- **Figuras:**
  - `../puremacro/examples/output/tvecm.png`

### tvp_var_demo

- **Descripción:** Time-varying-parameter VAR (Primiceri-style FFBS Gibbs).
- **Estado:** PASS
- **Tiempo de ejecución:** 3.429 s
- **Última ejecución:** 2026-12-23T06:07:46Z
- **Figuras:**
  - `../puremacro/examples/output/tvp_var.png`

### tvp_var_sv_demo

- **Descripción:** TVP-VAR with stochastic volatility (Primiceri 2005, KSC sampler).
- **Estado:** PASS
- **Tiempo de ejecución:** 5.156 s
- **Última ejecución:** 2026-12-23T06:07:51Z
- **Figuras:**
  - `../puremacro/examples/output/tvp_var_sv.png`

### vintage_news_noise

- **Descripción:** Are GDP revisions news or noise? A cross-country answer.
- **Estado:** PASS
- **Tiempo de ejecución:** 23.149 s
- **Última ejecución:** 2026-12-23T06:08:15Z
- **Figuras:** ninguna

### vintage_revisions

- **Descripción:** Real-time vintages and forecast revisions.
- **Estado:** PASS
- **Tiempo de ejecución:** 1.178 s
- **Última ejecución:** 2026-12-23T06:08:16Z
- **Figuras:**
  - `../puremacro/examples/output/vintage_revisions.png`

### vulnerable_growth

- **Descripción:** Adrian-Boyarchenko-Giannone (2019) vulnerable-growth demo.
- **Estado:** PASS
- **Tiempo de ejecución:** 63.626 s
- **Última ejecución:** 2026-12-23T06:09:19Z
- **Figuras:**
  - `../puremacro/examples/output/vulnerable_growth.png`

### wavelet_business_cycle

- **Descripción:** Wavelet variance decomposition of a synthetic GDP-like series.
- **Estado:** PASS
- **Tiempo de ejecución:** 0.58 s
- **Última ejecución:** 2026-12-23T06:09:20Z
- **Figuras:**
  - `../puremacro/examples/output/wavelet_business_cycle.png`

## SKIP (7)

### asset_composition_dynamics

- **Descripción:** Investment composition over time, per country, from the augmented asset-breakdown panel.
- **Estado:** SKIP
- **Motivo:** local data file missing
- **Tiempo de ejecución:** 0.302 s
- **Última ejecución:** 2026-12-23T05:59:38Z
- **Figuras:** ninguna

### bloom2009

- **Descripción:** Bloom (2009)-style uncertainty-shock VAR replication on quarterly USA data.
- **Estado:** SKIP
- **Motivo:** local data file missing
- **Tiempo de ejecución:** 1.114 s
- **Última ejecución:** 2026-12-23T05:59:41Z
- **Figuras:** ninguna

### caldara_iacoviello

- **Descripción:** Caldara-Iacoviello (2022)-style geopolitical-risk shock VAR on USA quarterly data.
- **Estado:** SKIP
- **Motivo:** local data file missing
- **Tiempo de ejecución:** 1.003 s
- **Última ejecución:** 2026-12-23T05:59:43Z
- **Figuras:** ninguna

### govt_vs_private_investment

- **Descripción:** Government vs private investment shares from the augmented panel.
- **Estado:** SKIP
- **Motivo:** local data file missing
- **Tiempo de ejecución:** 0.343 s
- **Última ejecución:** 2026-12-23T06:02:00Z
- **Figuras:** ninguna

### lp_panel_dk

- **Descripción:** Panel local projection of GDP on uncertainty with Driscoll-Kraay SE.
- **Estado:** SKIP
- **Motivo:** local data file missing
- **Tiempo de ejecución:** 1.117 s
- **Última ejecución:** 2026-12-23T06:02:49Z
- **Figuras:** ninguna

### narrative_event_study

- **Descripción:** Event study around the largest narrative-IV episodes per country.
- **Estado:** SKIP
- **Motivo:** requires local narrative-IV panel + MAV wedges file (not shipped)
- **Tiempo de ejecución:** 0.0 s
- **Última ejecución:** 2026-12-23T06:03:02Z
- **Figuras:** ninguna

### narrative_panel_lp

- **Descripción:** Cross-country fiscal-multiplier panel local projection using the homogeneous narrative-IV panel as the shock series and the wedges-panel RGDP as the outcome.
- **Estado:** SKIP
- **Motivo:** local data file missing
- **Tiempo de ejecución:** 0.701 s
- **Última ejecución:** 2026-12-23T06:04:50Z
- **Figuras:** ninguna

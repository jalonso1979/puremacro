> 🇬🇧 English · 🇪🇸 [Español](es/examples_gallery.md)

# puremacro examples gallery

Generated: 2026-12-23T06:09:20Z

PASS means the example ran. Some examples use fallback data. Report commands write to temporary directories. The sovereign brief uses a 61 × 11 grid, 5,000 periods and two seeds to test execution. See the [grid study](brief_sovereign_risk.md) for accuracy.

| Status | Count |
|---|---|
| PASS | 102 |
| SKIP | 7 |
| FAIL | 1 |

## FAIL (1)

### romer_romer_2010_replication

- **Description:** Original-data Romer–Romer (2010) baseline and independent evidence.
- **Status:** FAIL
- **Reason:** Only t_h10 failed. RR2010 baseline: FAIL; h10=-3.08081276, t=-3.52499608
- **Runtime:** 1.626 s
- **Last run:** 2026-12-23T06:05:14Z
- **Figures:** none

## PASS (102)

### anderson_rubin_weak_iv_demo

- **Description:** Weak-instrument-robust Anderson-Rubin inference for local projections (LP-IV).
- **Status:** PASS
- **Runtime:** 3.848 s
- **Last run:** 2026-12-23T05:59:37Z
- **Figures:**
  - `../puremacro/examples/output/anderson_rubin_weak_iv_demo.png`

### bandpass_cycles_comparison

- **Description:** Business cycle filtering comparison: Baxter-King, Christiano-Fitzgerald, Beveridge-Nelson & Hamilton.
- **Status:** PASS
- **Runtime:** 1.343 s
- **Last run:** 2026-12-23T05:59:39Z
- **Figures:**
  - `../puremacro/examples/output/bandpass_cycles_comparison.png`

### berkowitz_demo

- **Description:** Berkowitz (2001) joint LR test: a more powerful PIT diagnostic.
- **Status:** PASS
- **Runtime:** 0.843 s
- **Last run:** 2026-12-23T05:59:40Z
- **Figures:** none

### bvar_fan_chart

- **Description:** Density forecast (fan chart) from a Minnesota-prior BVAR via Gibbs.
- **Status:** PASS
- **Runtime:** 1.326 s
- **Last run:** 2026-12-23T05:59:42Z
- **Figures:**
  - `../puremacro/examples/output/bvar_fan_chart.png`

### central_bank_narrative_sentiment

- **Description:** Central Bank Narrative Sentiment & Monetary Policy Transmission.
- **Status:** PASS
- **Runtime:** 1.832 s
- **Last run:** 2026-12-23T05:59:45Z
- **Figures:**
  - `../puremacro/examples/output/central_bank_narrative_sentiment.png`

### climate_dice_simulation

- **Description:** DICE Climate-Macroeconomic Simulation & Policy Analysis.
- **Status:** PASS
- **Runtime:** 1.861 s
- **Last run:** 2026-12-23T05:59:47Z
- **Figures:**
  - `../puremacro/examples/output/climate_dice_simulation.png`

### climate_sovereign_debt_risk

- **Description:** Climate Transition Risk and Sovereign Debt Sustainability.
- **Status:** PASS
- **Runtime:** 1.634 s
- **Last run:** 2026-12-23T05:59:49Z
- **Figures:**
  - `../puremacro/examples/output/climate_sovereign_debt_risk.png`

### cointegration_johansen

- **Description:** Engle-Granger and Johansen cointegration on a 3-variable simulated system.
- **Status:** PASS
- **Runtime:** 0.949 s
- **Last run:** 2026-12-23T05:59:50Z
- **Figures:** none

### dcc_volatility

- **Description:** Engle (2002) DCC: time-varying correlations among three return series.
- **Status:** PASS
- **Runtime:** 2.078 s
- **Last run:** 2026-12-23T05:59:52Z
- **Figures:**
  - `../puremacro/examples/output/dcc_volatility.png`

### dfm_bai_ng

- **Description:** High-dimensional dynamic factor model: Bai-Ng IC + PCA factors.
- **Status:** PASS
- **Runtime:** 0.606 s
- **Last run:** 2026-12-23T05:59:52Z
- **Figures:**
  - `../puremacro/examples/output/dfm_bai_ng.png`

### dfm_nowcast_kalman

- **Description:** Single-factor dynamic factor model via the Kalman filter.
- **Status:** PASS
- **Runtime:** 0.567 s
- **Last run:** 2026-12-23T05:59:53Z
- **Figures:**
  - `../puremacro/examples/output/dfm_nowcast_kalman.png`

### did_callaway_santanna_demo

- **Description:** Callaway-Sant'Anna + Sun-Abraham staggered DiD demo.
- **Status:** PASS
- **Runtime:** 1.054 s
- **Last run:** 2026-12-23T05:59:54Z
- **Figures:** none

### diebold_yilmaz_spillover

- **Description:** Diebold-Yilmaz (2012) volatility-spillover index on a synthetic 4-variable VAR.
- **Status:** PASS
- **Runtime:** 0.946 s
- **Last run:** 2026-12-23T05:59:55Z
- **Figures:** none

### distributional_trade_ge

- **Description:** Synthetic GE tariff experiment with synthetic household groups.
- **Status:** PASS
- **Runtime:** 1.314 s
- **Last run:** 2026-12-23T05:59:56Z
- **Figures:** none

### dsge_ar1_demo

- **Description:** Toy AR(1) state-space — demonstrates puremacro.dsge.estimate_dsge.
- **Status:** PASS
- **Runtime:** 41.982 s
- **Last run:** 2026-12-23T06:00:38Z
- **Figures:** none

### dsge_markov_switching

- **Description:** Markov-Switching DSGE Perturbation: Monetary Policy Regimes & Analytical GIRFs.
- **Status:** PASS
- **Runtime:** 1.587 s
- **Last run:** 2026-12-23T06:00:40Z
- **Figures:**
  - `../puremacro/examples/output/dsge_markov_switching.png`

### dsge_news_shocks

- **Description:** DSGE News & Anticipated Shocks Engine: State Augmentation & Variance Decomposition.
- **Status:** PASS
- **Runtime:** 1.781 s
- **Last run:** 2026-12-23T06:00:42Z
- **Figures:**
  - `../puremacro/examples/output/dsge_news_shocks.png`

### dsge_nk_sketchpad

- **Description:** Three-equation New Keynesian model, written as equations rather than matrices.
- **Status:** PASS
- **Runtime:** 1.051 s
- **Last run:** 2026-12-23T06:00:43Z
- **Figures:** none

### dsge_nuts_estimation

- **Description:** Bayesian DSGE Estimation via No-U-Turn Sampler (NUTS) Hamiltonian Monte Carlo.
- **Status:** PASS
- **Runtime:** 30.394 s
- **Last run:** 2026-12-23T06:01:13Z
- **Figures:**
  - `../puremacro/examples/output/dsge_nuts_autocorr.png`
  - `../puremacro/examples/output/dsge_nuts_estimation.png`
  - `../puremacro/examples/output/dsge_nuts_posterior.png`
  - `../puremacro/examples/output/dsge_nuts_trace.png`

### dsge_optimal_discretion

- **Description:** Optimal Monetary Policy: Markov-Perfect Discretion vs LQ Commitment.
- **Status:** PASS
- **Runtime:** 1.454 s
- **Last run:** 2026-12-23T06:01:15Z
- **Figures:**
  - `../puremacro/examples/output/dsge_optimal_discretion.png`

### dsge_particle_filter_sv

- **Description:** Nonlinear DSGE Particle Filtering with Stochastic Volatility (BPF vs Constant Baseline).
- **Status:** PASS
- **Runtime:** 1.796 s
- **Last run:** 2026-12-23T06:01:16Z
- **Figures:**
  - `../puremacro/examples/output/dsge_particle_filter_sv.png`

### dsge_rbc_klein

- **Description:** Linearised RBC model solved with the Klein (2000) QZ method.
- **Status:** PASS
- **Runtime:** 1.417 s
- **Last run:** 2026-12-23T06:01:18Z
- **Figures:**
  - `../puremacro/examples/output/dsge_rbc_klein.png`

### dsge_var_estimation

- **Description:** DSGE-VAR Hybrid Estimation & Marginal Data Density Optimization.
- **Status:** PASS
- **Runtime:** 1.908 s
- **Last run:** 2026-12-23T06:01:20Z
- **Figures:**
  - `../puremacro/examples/output/dsge_var_estimation.png`

### dsge_workbench

- **Description:** Saved DSGE experiments with an independently known AR(1) response.
- **Status:** PASS
- **Runtime:** 1.282 s
- **Last run:** 2026-12-23T06:01:21Z
- **Figures:** none

### empirical_benchmark_replications

- **Description:** Empirical Benchmark Replications: Galí (1999) & Mertens-Ravn (2013).
- **Status:** PASS
- **Runtime:** 2.267 s
- **Last run:** 2026-12-23T06:01:23Z
- **Figures:**
  - `../puremacro/examples/output/empirical_benchmark_replications.png`

### equilibrium_branches

- **Description:** Trace a stylized fixed-saving growth model and independently check its folds.
- **Status:** PASS
- **Runtime:** 1.55 s
- **Last run:** 2026-12-23T06:01:25Z
- **Figures:** none

### equilibrium_linearization

- **Description:** Run shared derivatives: python -m puremacro.examples.equilibrium_linearization --output /tmp/equilibrium-derivatives.
- **Status:** PASS
- **Runtime:** 3.107 s
- **Last run:** 2026-12-23T06:01:28Z
- **Figures:** none

### exact_diffuse_kalman

- **Description:** Exact-diffuse Kalman initialisation (Koopman-Durbin 2003).
- **Status:** PASS
- **Runtime:** 0.389 s
- **Last run:** 2026-12-23T06:01:28Z
- **Figures:**
  - `../puremacro/examples/output/exact_diffuse_kalman.png`

### fetch_fred_demo

- **Description:** Live FRED fetch + LP + markdown report — full pipeline.
- **Status:** PASS
- **Runtime:** 1.898 s
- **Last run:** 2026-12-23T06:01:30Z
- **Figures:**
  - `../puremacro/examples/output/fetch_fred_demo.png`

### first_brief_fiscal

- **Description:** Fiscal policy brief: the US government spending multiplier at two and four years, with and without slack, on Ramey and Zubairy's historical data.
- **Status:** PASS
- **Runtime:** 1.559 s
- **Last run:** 2026-12-23T06:01:32Z
- **Figures:** none

### first_brief_sovereign

- **Description:** Sovereign-risk policy brief: reentry, income volatility and persistence.
- **Status:** PASS
- **Runtime:** 1.306 s
- **Last run:** 2026-12-23T06:01:33Z
- **Figures:** none

### first_brief_tariffs

- **Description:** Your first policy brief: a 10% US tariff across all modeled Chinese sectors on the bundled OECD ICIO 2019 table, national EV with its price / factor-income / fiscal split, and synthetic household g...
- **Status:** PASS
- **Runtime:** 10.337 s
- **Last run:** 2026-12-23T06:01:43Z
- **Figures:** none

### fm_ols_dols_demo

- **Description:** Phillips-Hansen FM-OLS and Stock-Watson DOLS vs naive OLS on a known cointegrating DGP.
- **Status:** PASS
- **Runtime:** 1.23 s
- **Last run:** 2026-12-23T06:01:45Z
- **Figures:**
  - `../puremacro/examples/output/fm_ols_dols.png`

### forecast_density_eval

- **Description:** Density-forecast evaluation: PIT, CRPS, KLIC for two competing models.
- **Status:** PASS
- **Runtime:** 1.209 s
- **Last run:** 2026-12-23T06:01:46Z
- **Figures:**
  - `../puremacro/examples/output/forecast_density_eval.png`

### gali_1999_hours

- **Description:** Gali (1999 AER) technology shocks and the hours debate — BQ long-run SVAR on real US data.
- **Status:** PASS
- **Runtime:** 1.787 s
- **Last run:** 2026-12-23T06:01:48Z
- **Figures:**
  - `../puremacro/examples/output/gali_1999_hours.png`

### garch_midas_macro_volatility

- **Description:** GARCH-MIDAS mixed-frequency volatility model (Engle, Ghysels & Sohn 2013).
- **Status:** PASS
- **Runtime:** 1.51 s
- **Last run:** 2026-12-23T06:01:49Z
- **Figures:**
  - `../puremacro/examples/output/garch_midas_macro_volatility.png`

### gfevd_spillover

- **Description:** Diebold-Yilmaz spillover with GFEVD: order-invariance demo.
- **Status:** PASS
- **Runtime:** 0.955 s
- **Last run:** 2026-12-23T06:01:50Z
- **Figures:** none

### gk_robust_from_gibbs

- **Description:** Posterior-aware sign-restriction bands: Giacomini-Kitagawa 2021 fed by ``minnesota_gibbs`` posterior draws.
- **Status:** PASS
- **Runtime:** 4.414 s
- **Last run:** 2026-12-23T06:01:55Z
- **Figures:**
  - `../puremacro/examples/output/gk_robust_from_gibbs.png`

### gk_robust_signs

- **Description:** Giacomini-Kitagawa (2021) robust bands vs RWZ posterior bands on a sign-restricted SVAR.
- **Status:** PASS
- **Runtime:** 3.031 s
- **Last run:** 2026-12-23T06:01:58Z
- **Figures:**
  - `../puremacro/examples/output/gk_robust_signs.png`

### global_fiscal_stance

- **Description:** Global fiscal stance — sum of signed narrative magnitudes across the homogeneous IV panel, per quarter.
- **Status:** PASS
- **Runtime:** 0.839 s
- **Last run:** 2026-12-23T06:01:58Z
- **Figures:**
  - `../puremacro/examples/output/global_fiscal_stance.csv`
  - `../puremacro/examples/output/global_fiscal_stance.png`

### glp_lambda_search

- **Description:** Empirical-Bayes hyperparameter search for a Minnesota BVAR (Giannone-Lenza-Primiceri 2015, simplified).
- **Status:** PASS
- **Runtime:** 1.612 s
- **Last run:** 2026-12-23T06:02:00Z
- **Figures:**
  - `../puremacro/examples/output/glp_lambda_search.png`

### hank_sequence_space

- **Description:** Sequence-Space HANK Model Simulation & Multiplier Decomposition.
- **Status:** PASS
- **Runtime:** 2.192 s
- **Last run:** 2026-12-23T06:02:03Z
- **Figures:**
  - `../puremacro/examples/output/hank_sequence_space.png`

### hank_sequence_space_bridge

- **Description:** Heterogeneous-Agent New Keynesian (HANK) Sequence-Space Bridge (.mod).
- **Status:** PASS
- **Runtime:** 2.262 s
- **Last run:** 2026-12-23T06:02:05Z
- **Figures:**
  - `../puremacro/examples/output/hank_sequence_space_bridge.png`

### har_realized_vol

- **Description:** Corsi (2009) HAR-RV regression on simulated intra-day returns.
- **Status:** PASS
- **Runtime:** 1.52 s
- **Last run:** 2026-12-23T06:02:06Z
- **Figures:**
  - `../puremacro/examples/output/har_realized_vol.png`

### heterogeneous_expectations

- **Description:** Dated Gaussian news and present-value New Keynesian forecasts.
- **Status:** PASS
- **Runtime:** 2.495 s
- **Last run:** 2026-12-23T06:02:09Z
- **Figures:** none

### hfi_gertler_karadi

- **Description:** HFI monetary-policy shock: synthetic Gertler-Karadi 2015-style pipeline.
- **Status:** PASS
- **Runtime:** 1.893 s
- **Last run:** 2026-12-23T06:02:11Z
- **Figures:**
  - `../puremacro/examples/output/hfi_gertler_karadi.png`

### household_trade_policy

- **Description:** ENIGH 2022: food-price exposure and explicitly financed compensation.
- **Status:** PASS
- **Runtime:** 29.2 s
- **Last run:** 2026-12-23T06:02:40Z
- **Figures:** none

### identification_robust_sets

- **Description:** Disconnected structural confidence sets and a grid that misses them.
- **Status:** PASS
- **Runtime:** 1.655 s
- **Last run:** 2026-12-23T06:02:42Z
- **Figures:** none

### kilian_2009_oil

- **Description:** Kilian (2009 AER) "Not All Oil Price Shocks Are Alike" — recursive oil-market VAR with historical decomposition.
- **Status:** PASS
- **Runtime:** 2.897 s
- **Last run:** 2026-12-23T06:02:45Z
- **Figures:**
  - `../puremacro/examples/output/kilian_2009_oil.png`

### la_lp_pmw_demo

- **Description:** Lag-augmented LP (Montiel Olea & Plagborg-Møller 2021) vs Newey-West Jordà LP.
- **Status:** PASS
- **Runtime:** 1.614 s
- **Last run:** 2026-12-23T06:02:46Z
- **Figures:**
  - `../puremacro/examples/output/la_lp_pmw.png`

### labor_flows_demo

- **Description:** Labor-force transitions demo using the Shimer 2-state fallback.
- **Status:** PASS
- **Runtime:** 0.425 s
- **Last run:** 2026-12-23T06:02:47Z
- **Figures:** none

### lp_asymmetric_tenreyro

- **Description:** Tenreyro-Thwaites (2016)-style asymmetric local projection on synthetic data.
- **Status:** PASS
- **Runtime:** 1.079 s
- **Last run:** 2026-12-23T06:02:48Z
- **Figures:** none

### lp_smooth_demo

- **Description:** Barnichon-Brownlees (2019) smoothed local projections on synthetic data.
- **Status:** PASS
- **Runtime:** 1.379 s
- **Last run:** 2026-12-23T06:02:50Z
- **Figures:** none

### lwui_wage_demo

- **Description:** LWUI-wage demo: labor x uncertainty x wage triple co-occurrence.
- **Status:** PASS
- **Runtime:** 1.879 s
- **Last run:** 2026-12-23T06:02:52Z
- **Figures:** none

### mcmc_diagnostics

- **Description:** MCMC convergence diagnostics on a real Gibbs sampler.
- **Status:** PASS
- **Runtime:** 1.682 s
- **Last run:** 2026-12-23T06:02:54Z
- **Figures:**
  - `../puremacro/examples/output/mcmc_diagnostics.png`

### midas_quarterly_monthly

- **Description:** MIDAS nowcasting: quarterly y on monthly x.
- **Status:** PASS
- **Runtime:** 1.493 s
- **Last run:** 2026-12-23T06:02:55Z
- **Figures:**
  - `../puremacro/examples/output/midas_quarterly_monthly.png`

### mle_sandwich_demo

- **Description:** Bring-your-own-likelihood: Student-t MLE with sandwich SE.
- **Status:** PASS
- **Runtime:** 1.072 s
- **Last run:** 2026-12-23T06:02:56Z
- **Figures:** none

### ms_var_business_cycle

- **Description:** Two-regime MSIH MS-VAR for a recession dating exercise.
- **Status:** PASS
- **Runtime:** 1.835 s
- **Last run:** 2026-12-23T06:02:58Z
- **Figures:**
  - `../puremacro/examples/output/ms_var_business_cycle.png`

### narrative_bursts_and_transcripts

- **Description:** Narrative Macroeconomics: Transcripts, Dynamic Topics, Burst Anomalies, and SVARs.
- **Status:** PASS
- **Runtime:** 2.169 s
- **Last run:** 2026-12-23T06:03:00Z
- **Figures:**
  - `../puremacro/examples/output/narrative_bursts_and_transcripts.png`

### narrative_custom_corpus

- **Description:** Custom-corpus pipeline (workflow A): user-supplied texts → keyword scoring → quarterly IV → diagnostics. No network, no LLM.
- **Status:** PASS
- **Runtime:** 1.686 s
- **Last run:** 2026-12-23T06:03:02Z
- **Figures:**
  - `../puremacro/examples/output/narrative_custom_corpus.png`

### narrative_g7_panel

- **Description:** G7 narrative-instrument panel demo.
- **Status:** PASS
- **Runtime:** 35.54 s
- **Last run:** 2026-12-23T06:03:38Z
- **Figures:**
  - `../puremacro/examples/output/narrative_g7_panel.png`

### narrative_homogeneous_panel

- **Description:** Build the homogeneous cross-country fiscal-narrative-IV panel.
- **Status:** PASS
- **Runtime:** 4.025 s
- **Last run:** 2026-12-23T06:03:42Z
- **Figures:**
  - `../puremacro/examples/output/homogeneous_panel.png`
  - `../puremacro/examples/output/narrative_iv_panel_consumption.csv`
  - `../puremacro/examples/output/narrative_iv_panel_dedup_audit.csv`
  - `../puremacro/examples/output/narrative_iv_panel_investment.csv`
  - `../puremacro/examples/output/narrative_iv_panel_long.csv`
  - `../puremacro/examples/output/narrative_iv_panel_quarterly.csv`

### narrative_indices_demo

- **Description:** Narrative indices demo — assembles all six indices from a synthetic in-process corpus and prints summary statistics.
- **Status:** PASS
- **Runtime:** 1.168 s
- **Last run:** 2026-12-23T06:03:43Z
- **Figures:** none

### narrative_llm_pipeline

- **Description:** End-to-end LLM pipeline (workflow C): a small corpus → LLM scoring → ``NarrativeInstrument``.
- **Status:** PASS
- **Runtime:** 1.177 s
- **Last run:** 2026-12-23T06:03:44Z
- **Figures:** none

### narrative_local_llm

- **Description:** Run puremacro's narrative LLM features for FREE on a local model.
- **Status:** PASS
- **Runtime:** 1.191 s
- **Last run:** 2026-12-23T06:03:45Z
- **Figures:** none

### narrative_multilingual_live

- **Description:** Live multilingual fetch + IMF Article-IV + Google News across the G7 countries plus the IMF and ECB.
- **Status:** PASS
- **Runtime:** 64.007 s
- **Last run:** 2026-12-23T06:04:49Z
- **Figures:**
  - `../puremacro/examples/output/narrative_multilingual_live.png`

### narrative_ramey_2011

- **Description:** Replication-layer demo (workflow B): Ramey (2011) defense-news narrative instrument → ``proxy_svar`` on a small US-style VAR → spending-multiplier-style IRF.
- **Status:** PASS
- **Runtime:** 2.27 s
- **Last run:** 2026-12-23T06:04:52Z
- **Figures:**
  - `../puremacro/examples/output/narrative_ramey_2011.png`

### narrative_romer_romer_2010

- **Description:** Replication-layer demo (workflow B): Romer-Romer (2010) US tax narrative shocks → comparison against the Ramey defense-news series.
- **Status:** PASS
- **Runtime:** 1.873 s
- **Last run:** 2026-12-23T06:04:54Z
- **Figures:**
  - `../puremacro/examples/output/narrative_rr_vs_ramey.png`

### narrative_sign_adrr

- **Description:** Narrative sign restrictions (Antolín-Díaz & Rubio-Ramírez 2018) — the October 1979 Volcker episode as an identification input.
- **Status:** PASS
- **Runtime:** 2.438 s
- **Last run:** 2026-12-23T06:04:56Z
- **Figures:**
  - `../puremacro/examples/output/narrative_sign_adrr.png`

### narrative_us_canonical_compare

- **Description:** Link a user's US narrative-instrument series to the canonical published instruments: Ramey (2011) defense news, Romer-Romer (2010) exogenous tax, Mertens-Ravn (2013) unanticipated tax.
- **Status:** PASS
- **Runtime:** 2.04 s
- **Last run:** 2026-12-23T06:04:58Z
- **Figures:**
  - `../puremacro/examples/output/narrative_us_canonical_compare.png`

### non_gaussian_svar

- **Description:** SVAR identification by non-Gaussianity (Lanne-Meitz-Saikkonen 2017).
- **Status:** PASS
- **Runtime:** 1.651 s
- **Last run:** 2026-12-23T06:05:00Z
- **Figures:**
  - `../puremacro/examples/output/non_gaussian_svar.png`

### nowcasting_gdp_news

- **Description:** Mixed-Frequency GDP Nowcasting & News Decomposition.
- **Status:** PASS
- **Runtime:** 3.457 s
- **Last run:** 2026-12-23T06:05:04Z
- **Figures:**
  - `../puremacro/examples/output/nowcasting_gdp_news.png`

### penalized_macro_forecasting

- **Description:** High-Dimensional Penalized Macroeconomic Forecasting.
- **Status:** PASS
- **Runtime:** 1.886 s
- **Last run:** 2026-12-23T06:05:05Z
- **Figures:**
  - `../puremacro/examples/output/penalized_macro_forecasting.png`

### posterior_predictive_fan

- **Description:** Posterior-predictive fan chart from BVAR Gibbs draws.
- **Status:** PASS
- **Runtime:** 1.662 s
- **Last run:** 2026-12-23T06:05:07Z
- **Figures:**
  - `../puremacro/examples/output/posterior_predictive_fan.png`

### ramey_zubairy_2018_multipliers

- **Description:** Ramey-Zubairy (2018 JPE) spending multipliers — LP-IV with military news shocks on 126 years of US data.
- **Status:** PASS
- **Runtime:** 2.013 s
- **Last run:** 2026-12-23T06:05:09Z
- **Figures:**
  - `../puremacro/examples/output/ramey_zubairy_2018_multipliers.png`

### regime_workflow

- **Description:** End-to-end regime workflow: Bai-Perron breaks → regime indicator → regime-conditional LP.
- **Status:** PASS
- **Runtime:** 2.423 s
- **Last run:** 2026-12-23T06:05:12Z
- **Figures:**
  - `../puremacro/examples/output/regime_workflow.png`

### report_workflow

- **Description:** Render LP and IRF results as Markdown / LaTeX tables ready to drop into a paper or a Quarto / Jupyter notebook on iPad.
- **Status:** PASS
- **Runtime:** 1.199 s
- **Last run:** 2026-12-23T06:05:13Z
- **Figures:** none

### scf_aiyagari

- **Description:** Aiyagari (1994) calibrated to the Survey of Consumer Finances.
- **Status:** PASS
- **Runtime:** 47.447 s
- **Last run:** 2026-12-23T06:06:02Z
- **Figures:** none

### shock_atlas_demo

- **Description:** Shock-atlas registry demo.
- **Status:** PASS
- **Runtime:** 2.055 s
- **Last run:** 2026-12-23T06:06:04Z
- **Figures:** none

### sigma_decomposition

- **Description:** SigmaObject volatility decomposition — Python equivalent of ``MASTER_VolatilityDecomposition_Labor.m``.
- **Status:** PASS
- **Runtime:** 1.368 s
- **Last run:** 2026-12-23T06:06:05Z
- **Figures:** none

### sign_restrictions_uhlig

- **Description:** Uhlig (2005)-style sign-restricted SVAR on a synthetic 3-variable DGP.
- **Status:** PASS
- **Runtime:** 1.196 s
- **Last run:** 2026-12-23T06:06:07Z
- **Figures:** none

### simulation_aware_smm

- **Description:** Simulation uncertainty in a Gaussian mean fit, with AR(1)/Markov checks.
- **Status:** PASS
- **Runtime:** 1.37 s
- **Last run:** 2026-12-23T06:06:08Z
- **Figures:** none

### sovereign_adaptation

- **Description:** Synthetic adaptation/debt choices, joint grid refinement and domain checks.
- **Status:** PASS
- **Runtime:** 11.776 s
- **Last run:** 2026-12-23T06:06:20Z
- **Figures:** none

### sovereign_banking

- **Description:** Synthetic three-date sovereign-bank equilibria and separately labelled stress.
- **Status:** PASS
- **Runtime:** 4.25 s
- **Last run:** 2026-12-23T06:06:24Z
- **Figures:** none

### sovereign_own_data_brief

- **Description:** Own-data sovereign default risk, fiscal reaction, and stochastic DSA brief.
- **Status:** PASS
- **Runtime:** 3.024 s
- **Last run:** 2026-12-23T06:06:27Z
- **Figures:** none

### spectral_business_cycle

- **Description:** Spectral analysis of a synthetic business-cycle-style series.
- **Status:** PASS
- **Runtime:** 0.469 s
- **Last run:** 2026-12-23T06:06:27Z
- **Figures:**
  - `../puremacro/examples/output/spectral_business_cycle.png`

### structural_irf_matching

- **Description:** Empirical LPs -> joint sampling covariance -> a three-equation NK model.
- **Status:** PASS
- **Runtime:** 2.166 s
- **Last run:** 2026-12-23T06:06:30Z
- **Figures:** none

### study_workflows

- **Description:** Three offline workflow templates with recorded assumptions and inputs.
- **Status:** PASS
- **Runtime:** 2.014 s
- **Last run:** 2026-12-23T06:06:32Z
- **Figures:** none

### svariv_mertens_ravn

- **Description:** Mertens-Ravn (2013)-style proxy-SVAR replication on synthetic data.
- **Status:** PASS
- **Runtime:** 1.489 s
- **Last run:** 2026-12-23T06:06:33Z
- **Figures:**
  - `../puremacro/examples/output/svariv_mertens_ravn_irf.png`

### synthetic_control_demo

- **Description:** Synthetic control on a simulated treatment.
- **Status:** PASS
- **Runtime:** 1.022 s
- **Last run:** 2026-12-23T06:06:34Z
- **Figures:**
  - `../puremacro/examples/output/synthetic_control.png`

### synthetic_did_california_prop99

- **Description:** Synthetic Difference-in-Differences causal policy evaluation (Arkhangelsky et al. 2021).
- **Status:** PASS
- **Runtime:** 1.909 s
- **Last run:** 2026-12-23T06:06:36Z
- **Figures:**
  - `../puremacro/examples/output/synthetic_did_prop99.png`

### tariff_composite_lab

- **Description:** Comparative composite tariff and household distributional policy lab.
- **Status:** PASS
- **Runtime:** 35.62 s
- **Last run:** 2026-12-23T06:07:12Z
- **Figures:** none

### trade_adjustment_households

- **Description:** Conditional supplier adjustment linked to observed ENIGH household baskets.
- **Status:** PASS
- **Runtime:** 14.161 s
- **Last run:** 2026-12-23T06:07:26Z
- **Figures:** none

### trade_reallocation

- **Description:** Illustrative joint trade transition with three real adjustment costs.
- **Status:** PASS
- **Runtime:** 13.341 s
- **Last run:** 2026-12-23T06:07:39Z
- **Figures:** none

### tvar_threshold_demo

- **Description:** Self-exciting threshold VAR: regime-dependent dynamics.
- **Status:** PASS
- **Runtime:** 1.986 s
- **Last run:** 2026-12-23T06:07:41Z
- **Figures:**
  - `../puremacro/examples/output/tvar_threshold.png`

### tvecm_demo

- **Description:** Threshold cointegration / TVECM demo.
- **Status:** PASS
- **Runtime:** 1.565 s
- **Last run:** 2026-12-23T06:07:43Z
- **Figures:**
  - `../puremacro/examples/output/tvecm.png`

### tvp_var_demo

- **Description:** Time-varying-parameter VAR (Primiceri-style FFBS Gibbs).
- **Status:** PASS
- **Runtime:** 3.429 s
- **Last run:** 2026-12-23T06:07:46Z
- **Figures:**
  - `../puremacro/examples/output/tvp_var.png`

### tvp_var_sv_demo

- **Description:** TVP-VAR with stochastic volatility (Primiceri 2005, KSC sampler).
- **Status:** PASS
- **Runtime:** 5.156 s
- **Last run:** 2026-12-23T06:07:51Z
- **Figures:**
  - `../puremacro/examples/output/tvp_var_sv.png`

### vintage_news_noise

- **Description:** Are GDP revisions news or noise? A cross-country answer.
- **Status:** PASS
- **Runtime:** 23.149 s
- **Last run:** 2026-12-23T06:08:15Z
- **Figures:** none

### vintage_revisions

- **Description:** Real-time vintages and forecast revisions.
- **Status:** PASS
- **Runtime:** 1.178 s
- **Last run:** 2026-12-23T06:08:16Z
- **Figures:**
  - `../puremacro/examples/output/vintage_revisions.png`

### vulnerable_growth

- **Description:** Adrian-Boyarchenko-Giannone (2019) vulnerable-growth demo.
- **Status:** PASS
- **Runtime:** 63.626 s
- **Last run:** 2026-12-23T06:09:19Z
- **Figures:**
  - `../puremacro/examples/output/vulnerable_growth.png`

### wavelet_business_cycle

- **Description:** Wavelet variance decomposition of a synthetic GDP-like series.
- **Status:** PASS
- **Runtime:** 0.58 s
- **Last run:** 2026-12-23T06:09:20Z
- **Figures:**
  - `../puremacro/examples/output/wavelet_business_cycle.png`

## SKIP (7)

### asset_composition_dynamics

- **Description:** Investment composition over time, per country, from the augmented asset-breakdown panel.
- **Status:** SKIP
- **Reason:** local data file missing
- **Runtime:** 0.302 s
- **Last run:** 2026-12-23T05:59:38Z
- **Figures:** none

### bloom2009

- **Description:** Bloom (2009)-style uncertainty-shock VAR replication on quarterly USA data.
- **Status:** SKIP
- **Reason:** local data file missing
- **Runtime:** 1.114 s
- **Last run:** 2026-12-23T05:59:41Z
- **Figures:** none

### caldara_iacoviello

- **Description:** Caldara-Iacoviello (2022)-style geopolitical-risk shock VAR on USA quarterly data.
- **Status:** SKIP
- **Reason:** local data file missing
- **Runtime:** 1.003 s
- **Last run:** 2026-12-23T05:59:43Z
- **Figures:** none

### govt_vs_private_investment

- **Description:** Government vs private investment shares from the augmented panel.
- **Status:** SKIP
- **Reason:** local data file missing
- **Runtime:** 0.343 s
- **Last run:** 2026-12-23T06:02:00Z
- **Figures:** none

### lp_panel_dk

- **Description:** Panel local projection of GDP on uncertainty with Driscoll-Kraay SE.
- **Status:** SKIP
- **Reason:** local data file missing
- **Runtime:** 1.117 s
- **Last run:** 2026-12-23T06:02:49Z
- **Figures:** none

### narrative_event_study

- **Description:** Event study around the largest narrative-IV episodes per country.
- **Status:** SKIP
- **Reason:** requires local narrative-IV panel + MAV wedges file (not shipped)
- **Runtime:** 0.0 s
- **Last run:** 2026-12-23T06:03:02Z
- **Figures:** none

### narrative_panel_lp

- **Description:** Cross-country fiscal-multiplier panel local projection using the homogeneous narrative-IV panel as the shock series and the wedges-panel RGDP as the outcome.
- **Status:** SKIP
- **Reason:** local data file missing
- **Runtime:** 0.701 s
- **Last run:** 2026-12-23T06:04:50Z
- **Figures:** none

# Fuentes de `data_curso/`

*English summary at the end.*

Estos archivos son **instantáneas congeladas** de datos públicos de terceros y salidas numéricas reproducibles para **Slides 1–8** de *Macroeconomía Avanzada* (ITAM, otoño 2026), de modo que todos los scripts en `scripts/` y `figuras_curso.py` corran sin red y reproduzcan exactamente las cifras de las láminas.

**La licencia MIT de `puremacro` cubre el código, no estos datos.** Cada editor conserva sus derechos y términos de uso. **Si utiliza estos datos, cite siempre a los publicadores originales**, no a este curso ni a `puremacro`.

## Por editor

### U.S. Bureau of Economic Analysis (BEA), vía FRED

<https://www.bea.gov>

Obra del gobierno federal de EUA. Cite a BEA y a FRED (Federal Reserve Bank of St. Louis).

`A191RL1Q225SBEA.csv`, `GDPA.csv`, `GDPC1.csv`, `GPDI.csv`, `GPDIC1.csv`, `PCECC96.csv`, `PNFI.csv`, `Y001RC1Q027SBEA.csv`

### U.S. Bureau of Labor Statistics (BLS), vía FRED

<https://www.bls.gov>

Obra del gobierno federal de EUA. Cite a BLS y a FRED. Incluye CPS, JOLTS, LAUS y productividad.

`AKUR.csv`, `ALUR.csv`, `ARUR.csv`, `AWHI.csv`, `AZUR.csv`, `CAUR.csv`, `CE16OV.csv`, `CLF16OV.csv`, `CNP16OV.csv`, `COUR.csv`, `CPIAUCSL.csv`, `CPILFESL.csv`, `CTUR.csv`, `DCUR.csv`, `DEUR.csv`, `FLUR.csv`, `GAUR.csv`, `HIUR.csv`, `HOANBS.csv`, `IAUR.csv`, `IDUR.csv`, `ILUR.csv`, `INUR.csv`, `JTSHIL.csv`, `JTSJOL.csv`, `KSUR.csv`, `KYUR.csv`, `LAUR.csv`, `LEU0252916700Q.csv`, `LEU0252917300Q.csv`, `LEU0252918500Q.csv`, `LNS12027660.csv`, `LNS12027662.csv`, `LNS15000000.csv`, `LNS17000000.csv`, `LNS17100000.csv`, `LNS17200000.csv`, `LNS17400000.csv`, `LNS17500000.csv`, `LNS17600000.csv`, `LNS17800000.csv`, `LNS17900000.csv`, `LNU02027660.csv`, `LNU02027662.csv`, `MAUR.csv`, `MDUR.csv`, `MEUR.csv`, `MIUR.csv`, `MNUR.csv`, `MOUR.csv`, `MSUR.csv`, `MTUR.csv`, `NCUR.csv`, `NDUR.csv`, `NEUR.csv`, `NHUR.csv`, `NJUR.csv`, `NMUR.csv`, `NVUR.csv`, `NYUR.csv`, `OHUR.csv`, `OKUR.csv`, `OPHNFB.csv`, `ORUR.csv`, `OUTNFB.csv`, `PAUR.csv`, `PRS85006013.csv`, `PRS85006023.csv`, `PRS85006173.csv`, `RIUR.csv`, `SCUR.csv`, `SDUR.csv`, `TNUR.csv`, `TXUR.csv`, `UEMPLT5.csv`, `UNEMPLOY.csv`, `UNRATE.csv`, `USPRIV.csv`, `UTUR.csv`, `VAUR.csv`, `VTUR.csv`, `WAUR.csv`, `WIUR.csv`, `WVUR.csv`, `WYUR.csv`

### Board of Governors of the Federal Reserve System, vía FRED

<https://www.federalreserve.gov>

Incluye G.17, Z.1 (Financial Accounts), SCF y Distributional Financial Accounts. Cite a la Reserva Federal.

`FEDFUNDS.csv`, `INDPRO.csv`, `NCBEILQ027S.csv`, `TCU.csv`, `TNWMVBSNNCB.csv`, `WFRBSB50215.csv`, `WFRBSN09161.csv`, `WFRBSN40188.csv`, `WFRBST01134.csv`, `fomc_statements.csv`

### Federal Reserve Bank of Chicago (NFCI), vía FRED

<https://www.chicagofed.org>

Consulte los términos del editor. Cite al Chicago Fed.

`NFCI.csv`

### NBER (fechas de recesión), vía FRED

<https://www.nber.org/research/business-cycle-dating>

Consulte los términos del editor. Cite al NBER Business Cycle Dating Committee.

`USREC.csv`

### Cboe Global Markets (VIX), vía FRED

<https://www.cboe.com>

Consulte los términos de Cboe antes de redistribuir.

`VIXCLS.csv`

### Otras series de FRED

<https://fred.stlouisfed.org>

Consulte la ficha de cada serie en FRED y los términos de su editor original.

`K1PTOTL1ES000.csv`, `M1NTOTL1ES000.csv`, `M1PTOTL1ES000.csv`, `NE.CON.PRVT.ZS.json.gz`, `NE.GDI.TOTL.ZS.json.gz`, `NY.GDP.MKTP.KD.json.gz`, `NY.GDP.PCAP.PP.KD.json.gz`, `PERIC.csv`, `PIRIC.csv`, `README.md`, `SP.POP.TOTL.json.gz`, `alfred_pib_primeras_publicaciones.csv`, `beveridge_uv.csv`, `cps_transiciones_mensuales.csv`, `paro_estatal_mensual.csv`

### OCDE (QNA, STES, MEI, ANA, KEI, LFS)

<https://data-explorer.oecd.org>

Reutilización con atribución según los términos de la OCDE. Cite a la OCDE.

`CPALTT01MXM659N.csv`, `CPGRLE01MXM659N.csv`, `IR3TIB01MXM156N.csv`, `LRUN64TTMXQ156S.csv`, `a1_ocde_cofog.csv`, `a1_ocde_cofog_2019.csv`, `a1_ocde_dos_perceptores_2023.csv`, `a1_ocde_indemnizacion.csv`, `a1_ocde_ingresos.csv`, `a1_ocde_isr_mexico_2023.csv`, `a1_ocde_progresividad.csv`, `a1_ocde_reemplazo.csv`, `a1_ocde_salario_minimo_ppa_2025.csv`, `oecd_ana_actividad.csv`, `oecd_fx_lcu_usd_q.csv`, `oecd_lfs_mex_prate_Q.csv`, `oecd_mei_mex_log_ip.csv`, `oecd_qna_ag_hogares.csv`, `oecd_qna_apertura.csv`, `oecd_qna_base_fija_Q.csv`, `oecd_qna_bkk.csv`, `oecd_qna_dglp17.csv`, `oecd_qna_kaldor.csv`, `oecd_qna_labor_margenes.csv`, `oecd_qna_labor_ramas.csv`, `oecd_qna_largo.csv`, `oecd_qna_largo_seams.csv`, `oecd_qna_mex_componentes_VQ.csv`, `oecd_qna_panel_meta.csv`, `oecd_qna_panel_nominal.csv`, `oecd_qna_scb.csv`, `oecd_stes_comp_con_real.csv.gz`, `oecd_stes_comp_deflator.csv.gz`, `oecd_stes_comp_employment.csv.gz`, `oecd_stes_comp_exports_real.csv.gz`, `oecd_stes_comp_gdp_nom.csv.gz`, `oecd_stes_comp_gfcf_real.csv.gz`, `oecd_stes_comp_govcon_real.csv.gz`, `oecd_stes_comp_imports_real.csv.gz`, `oecd_stes_revisiones_mex.csv`, `oecd_stes_vintages_gdp.csv.gz`, `oecd_urate_q.csv`

### Banco Mundial (World Development Indicators)

<https://data.worldbank.org>

Licencia CC BY 4.0. Cite al Banco Mundial.

`POPTOTMXA647NWDB.csv`, `POPTOTUSA647NWDB.csv`, `wb_credito_privado.csv`

### Penn World Table (Universidad de Groningen)

<https://www.rug.nl/ggdc/productivity/pwt/>

Licencia CC BY 4.0. Cite Feenstra, Inklaar y Timmer (2015).

`RGDPNAMXA666NRUG.csv`, `RKNANPMXA666NRUG.csv`

### INEGI — ENOE y ENIGH (agregados procesados)

<https://www.inegi.org.mx/>

Consulte los Términos de libre uso del INEGI. Cite al INEGI.

`enoe_stocks_monthly.csv`, `enoe_stocks_monthly.parquet`, `enoe_transitions_quarterly_observed.parquet`

### OIT — ILOSTAT

<https://ilostat.ilo.org>

Cite a ILOSTAT (OIT).

`ilo_informalidad.csv`, `ilo_informalidad_por_situacion.csv`, `ilo_informalidad_trimestral.csv`, `ilostat_urate_mex_usa.csv`

### Eurostat

<https://ec.europa.eu/eurostat>

Cite a Eurostat.

`qna_mercado_laboral.csv`

### Economic Policy Uncertainty

<https://www.policyuncertainty.com>

Cite Baker, Bloom y Davis (2016).

`epu_mex_mensual.csv`, `epu_usa_mensual.csv`

### John Fernald — PTF ajustada por utilización (FRBSF)

<https://www.frbsf.org/research-and-insights/data-and-indicators/total-factor-productivity-tfp/>

Cite Fernald (2014).

`fernald_tfp.csv`, `quarterly_tfp.xlsx`

### Federal Reserve Bank of Philadelphia — Real-Time Data Set & ALFRED

<https://www.philadelphiafed.org/surveys-and-data/real-time-data-research>

Cite a la Reserva Federal de Filadelfia.

`philfed_routputMvQd.csv`, `philfed_routputMvQd.xlsx`

### Archivos de réplica de artículos (Ramey–Zubairy 2018, Romer–Romer 2010, Galí 1999, Gertler–Karadi 2015, Devries et al. 2011)

Cite los artículos originales correspondientes.

`dglp_consolidaciones_trimestrales.csv`, `gali1999.csv`, `rz2018.csv`, `tax14_narrative_tax_shocks.csv`, `tax14_us_fiscal.csv`

### Jurado, Ludvigson y Ng (2015)

<https://www.sydneyludvigson.com>

Cite Jurado, Ludvigson y Ng (2015).

`jln_macro_usa.csv`

### EU KLEMS

<https://euklems-intanprod-llee.luiss.it>

Cite la base EU KLEMS.

`a2_euklems_usa_activos.csv`, `klems_labor_share.csv`, `korv_panel_klems.csv`

### EU KLEMS, edición de marzo de 2008

<https://www.rug.nl/ggdc/productivity/eu-klems/>

Cuotas de horas y remuneración del grupo de escolaridad alta, rama total.

`a1_klems_2008_horas_pagos.csv`

### Cara McDaniel (2007)

<https://paulklein.ca/newsite/teaching/mcdaniel_tax_2007.pdf>

Tasas impositivas medias sobre las bases económicas, edición de marzo de 2007.

`a1_mcdaniel_2003.csv`

### WSI Minimum Wage Database

<https://www.boeckler.de/pdf/ta_calculation_pps_mwdb.pdf>

Salarios mínimos por hora al 1 de enero de 2019, a paridad del poder adquisitivo.

`a1_salario_minimo_ppa.csv`

### Comisión Nacional de los Salarios Mínimos

<https://www.gob.mx/conasami>

Salario mínimo general mexicano, pesos por jornada.

`a1_minimo_mexico.csv`

### SSA e ISSA, programas de protección social en América

<https://www.ssa.gov/policy/docs/progdesc/ssptw/2018-2019/americas/>

Regímenes nacionales de protección por desempleo en 2019. México se contrasta con la OCDE.

`a1_seguro_americas_2019.csv`

### Banco Central Europeo

<https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/html/index.en.html>

Tasa de la facilidad de depósito, por fecha efectiva de cada cambio.

`a1_bce_deposito.csv`

### Banco de México

<https://www.banxico.org.mx>

Cite al Banco de México.

`banxico_comunicados.csv`, `banxico_stance_monthly.csv`

### OCDE, Eurostat, ABS, MHLW (e-Stat) y OIT: horas y ocupados de seis países

Cite a cada editor: OCDE (cuentas trimestrales, DF_QNA_BY_ACTIVITY_EMPDC), Eurostat (namq_10_a10_e), Australian Bureau of Statistics (Labour Force, Australia, 6202.0; CC BY 4.0), Ministerio de Salud, Trabajo y Bienestar de Japón (Encuesta Mensual del Trabajo, vía e-Stat) y OIT (ILOSTAT).

`horas_por_ocupado_insumos.csv`

### Salidas numéricas y paneles derivados del curso

Resultados reproducibles generados con puremacro a partir de las fuentes anteriores.

`a1_hechos_estilizados.json`, `a2_modelos_crecimiento.json`, `a3_riesgo_incertidumbre.json`, `a4_consumo_paises.csv`, `a4_cunas_precios.csv`, `a4_epu_industria_mensual.csv`, `a4_margenes_comparables.csv`, `a4_miu_cia_choques.csv`, `a4_rbc_momentos_extensiones.json`, `a4_tecnologias_obs.csv`, `a5_gk2015_eeuu.csv`, `a6_ahorro_adyacente.json`, `a6_aiyagari_egm.npz`, `a6_aiyagari_ss.npz`, `a6_aiyagari_usa.csv`, `a6_bienestar_transferencias.csv`, `a6_cho_cooley_anual_irfs.csv`, `a6_ciclos_ks.json`, `a6_ciclos_ks_refinada.json`, `a6_ciclos_observados_eeuu.json`, `a6_colas_enigh_trabajo.json`, `a6_dos_activos_equilibrio_general.csv`, `a6_dos_activos_equilibrio_general_resumen.json`, `a6_dos_activos_ge_sensibilidad.json`, `a6_dos_activos_ge_verificacion.json`, `a6_dos_activos_trayectorias.csv`, `a6_dos_activos_trayectorias_ge.csv`, `a6_dos_activos_usa_estacionario.json`, `a6_dos_activos_usa_sensibilidad.json`, `a6_dos_activos_usa_verificacion.json`, `a6_dos_fechas_cinco_estados.json`, `a6_empleo_participacion_usa.json`, `a6_empleo_riesgo_salario.json`, `a6_enoe_empleo_horas.csv`, `a6_enoe_momentos_edad_2005_2019.json`, `a6_enoe_momentos_edad_2016_2018.json`, `a6_enoe_momentos_edad_2023_2026.json`, `a6_enoe_panel_dinamico.json`, `a6_equilibrio_r.json`, `a6_fisco_usa_participacion.json`, `a6_fisco_usa_participacion_medias.json`, `a6_frisch_riesgo_empleo.json`, `a6_jornada_ciclica.json`, `a6_ks_irfs.json`, `a6_lorenz_scf_participacion.csv`, `a6_margenes_scf_participacion.csv`, `a6_participacion_programas_permanentes_usa.csv`, `a6_participacion_programas_permanentes_usa_malla35.csv`, `a6_persistencia_enoe.csv`, `a6_persistencia_salarial_nlsy97.json`, `a6_programas_cinco_pib.json`, `a6_programas_permanentes_usa.csv`, `a6_programas_permanentes_usa_malla1600.csv`, `a6_reglas_participacion_dos_activos.json`, `a6_reglas_participacion_un_activo.json`, `a6_scf2022_contrastes.csv`, `a6_scf2022_diagnosticos.json`, `a6_scf2022_empleo_colas.csv`, `a6_scf2022_quintiles.csv`, `a6_scf_psid_colas.csv`, `a6_scf_psid_percentiles.csv`, `a6_un_activo_sendas_ge.csv`, `a6_usa_liquidez_scf.json`, `a6_verificacion_programas_usa.csv`, `b1_empleo_horas_bls.csv`, `b2_labor_dmp_enoe.json`, `b2_margenes_estimados.json`, `b2_nk_hank_irfs.json`, `b2_sistemas_lineales.json`, `countries.json.gz`, `ip.csv.gz`, `m_bis.csv.gz`, `m_bis.meta.json`, `m_commodities.csv.gz`, `m_commodities.meta.json`, `m_eurostat.csv.gz`, `m_eurostat.meta.json`, `m_imf.csv.gz`, `m_imf.meta.json`, `m_oecd_lfs.csv.gz`, `m_oecd_lfs.meta.json`, `m_oecd_stes.csv.gz`, `m_oecd_stes.meta.json`, `m_oecd_vac.csv.gz`, `m_oecd_vac.meta.json`, `m_rates.csv.gz`, `m_rates.meta.json`, `m_stocks.csv.gz`, `m_stocks.meta.json`, `pwt110.xlsx`, `q_bis.csv.gz`, `q_bis.meta.json`, `q_eurostat_na.csv.gz`, `q_eurostat_na.meta.json`, `q_eurostat_vac.csv.gz`, `q_eurostat_vac.meta.json`, `q_ilo.csv.gz`, `q_ilo.meta.json`, `q_imf_nea.csv.gz`, `q_imf_nea.meta.json`, `q_oecd_gfcf_sector.csv.gz`, `q_oecd_gfcf_sector.meta.json`, `q_oecd_lfs.csv.gz`, `q_oecd_lfs.meta.json`, `q_oecd_pop.csv.gz`, `q_oecd_pop.meta.json`, `q_oecd_qna.csv.gz`, `q_oecd_qna.meta.json`, `q_oecd_vac.csv.gz`, `q_oecd_vac.meta.json`, `qna_gasto.csv`, `qna_meta.csv`, `qna_produccion.csv`, `qna_renta.csv`, `sahm.csv.gz`, `sahm.meta.json`, `t01_SAHMCURRENT.csv`, `t01_SAHMREALTIME.csv`, `t01_UNRATE.csv`, `t01_annual.csv.gz`, `t01_commodities.csv.gz`, `t01_countries.csv`, `t01_coverage_annual.csv`, `t01_coverage_monthly.csv`, `t01_coverage_quarterly.csv`, `t01_manifest.json`, `t01_monthly.csv.gz`, `t01_provenance.csv`, `t01_pwt110.csv.gz`, `t01_pwt110.meta.json`, `t01_pwt110_dictionary.csv`, `t01_pwt110_labor.csv.gz`, `t01_pwt110_labor.meta.json`, `t01_quarterly.csv.gz`, `t01_seams.csv`, `t01_series.csv`, `unemployment.csv.gz`, `wdi_countries.csv.gz`, `wdi_countries.meta.json`, `wedges_bca_1995_2025.csv`, `wedges_bca_curso.csv`, `wedges_bca_slim.csv`, `wedges_panel_BGP_clean_nu2.csv`, `y_eurostat_na.csv.gz`, `y_eurostat_na.meta.json`, `y_ilo.csv.gz`, `y_ilo.meta.json`, `y_imf_icsd.csv.gz`, `y_imf_icsd.meta.json`, `y_imf_nea.csv.gz`, `y_imf_nea.meta.json`, `y_maddison.csv.gz`, `y_maddison.meta.json`, `y_oecd_ana.csv.gz`, `y_oecd_ana.meta.json`, `y_wdi.csv.gz`, `y_wdi.meta.json`

---

## English summary

Frozen public-data snapshots and derived numerical tables used by the reproduction scripts for **Slides 1–8** of *Advanced Macroeconomics* (ITAM, fall 2026). **The MIT licence of `puremacro` covers code only, not third-party data.** Cite the original publishers listed above whenever reusing these series.

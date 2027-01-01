> 🇪🇸 Español · 🇬🇧 [English](../index.md)

# puremacro

**Macroeconometría y modelos estructurales sobre el núcleo científico de Python.**

[![Versión en PyPI](https://img.shields.io/pypi/v/puremacro.svg)](https://pypi.org/project/puremacro/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Entorno JupyterLite](https://img.shields.io/badge/JupyterLite-Live%20IDE-orange.svg)](https://jalonso1979.github.io/puremacro/)
[![Licencia: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Estime efectos de política, compare modelos económicos y exporte resultados
para una nota de investigación o de política. Comience con Python 3.11 o posterior:

```bash
python -m pip install puremacro
```

## Un archivo de Dynare, cinco reglas de política monetaria

[Pruebe las cinco reglas](../assets/dynare.html#es) · [Descargue el programa de Python](../assets/run_policy.py) · [Cite PureMacro](https://doi.org/10.5281/zenodo.24791177)

¿Puede una respuesta más firme a la inflación llevar a una subida menor de la tasa de interés? Cambie un solo coeficiente y siga el resultado durante ocho trimestres. PureMacro resuelve el archivo `.mod` original en Python, sin MATLAB ni Octave.

```python
from importlib.resources import files
import puremacro as pm

model = files("puremacro.dsge") / "_references" / "nk_policy.mod"
study = pm.dynare(model)
print(study.stoch_simul.irfs["inflation_eps"].iloc[:8])
```

Para usar su propio archivo, empiece con `pm.dynare.inspect("modelo.mod")`. PureMacro reconoce un subconjunto de los comandos de Dynare. Para la calibración original, las 32 respuestas de este ejemplo coinciden con los resultados guardados de Dynare 7.2 con una diferencia absoluta menor de 10⁻¹².

Con **7.5.0** puede [elegir una cartera y medir el costo de las órdenes ejecutadas](investment_research.md) o [calibrar un modelo de hogares](dp_economy.md) para que reproduzca las horas trabajadas y la razón capital-producto. El ejemplo fiscal compara el pago de la deuda con impuestos a la nómina o con recortes de transferencias.

En **7.4.0** también puede medir los efectos de una reforma de pensiones por generación, combinar instrumentos externos y restricciones de signo en un VAR estructural y evaluar pronósticos con los datos disponibles en cada fecha.

| Comience por su tarea | Primeros pasos |
|---|---|
| **Citar el software** | Cite el [DOI del proyecto](https://doi.org/10.5281/zenodo.24791177) e indique la versión que utilizó. [BibTeX](../assets/puremacro.bib) · [CITATION.cff](https://github.com/jalonso1979/puremacro/blob/v7.5.0/CITATION.cff) |
| **Analizar datos** | Estime un multiplicador del gasto público con el [informe fiscal](first_brief_fiscal.md) o una respuesta a un choque con el [inicio rápido](quickstart.md); luego explore las [fuentes de datos](micro_data.md) y los [flujos de investigación](research_workflows.md). |
| **Resolver modelos dinámicos** | [13 capítulos y tres ampliaciones con cuadernos ejecutables](dynamic_models.md) sobre crecimiento, ahorro, Dynare, hogares heterogéneos, pensiones, HANK y estimación estructural. [Ejecute un archivo de Dynare](dynare_port.md) · [Compare cuatro métodos](methods_lab.md) · [Valide su modelo](model_validation.md) |
| **Simular políticas** | Declare un modelo de hogares con [programación dinámica](dp.md), estudie la [transmisión monetaria](monetary_transmission.md) o construya un [contrafactual comercial](trade_accounting.md). |
| **Redactar un informe de política** | Ejecute un [experimento arancelario con datos públicos](first_brief_tariffs.md) y lea los efectos de bienestar nacionales y por hogares. |
| **Aprender o enseñar** | Elija una [ruta de cuadernos](notebooks.md) o use las [presentaciones del curso (`Slides 1–8`) y scripts de replicación](https://github.com/jalonso1979/puremacro/tree/main/curso) (ediciones archivadas de cuadernos abajo). |

**Guía de versiones:** Este código corresponde a **7.5.0**. Consulte las distribuciones disponibles en [PyPI](https://pypi.org/project/puremacro/) y compruebe su versión con `python -c "import puremacro as pm; print(pm.__version__)"`.

¿Le sirvió PureMacro? [Invíteme un café de US$1 por PayPal](https://jorgealonsoortiz.work/puremacro/#coffee).

Si su modelo DSGE tiene choques correlacionados o expresiones no lineales con adelantos de dos o más periodos, [revise qué resultados debe recalcular](research_reliability.md).

**Novedades de 7.3.0.** Ejecución nativa de Dynare en Python puro (`pm.dynare`), estimación DSGE difusa, HANK multiestado y kernels `[accel]`, `puremacro-mcp` 2.0, `.pmstudy` v3, protocolos unificados de resultados y la galería de validación de 21 subsistemas. [Migración desde Dynare](dynare_migration.md) · [Archivos originales de Dynare](dynare_examples.md).

**Novedades de 7.1.0.** [Compare cuatro métodos](methods_lab.md) y [compruebe la precisión](model_validation.md) al refinar la malla. Si su archivo de Dynare usa `predetermined_variables`, retire cualquier ajuste manual que compensara el tratamiento anterior de las fechas y [verifique las respuestas](dsge_parity_surface.md).

Consulte las [pruebas recomendadas y próximos hitos](research_reliability.md) y la [guía de actualización a 7.0.0](1.0_path.md).

En 7.0.0, los [escenarios VAR](var_scenarios.md) (`LinearPathCondition`, `conditional_forecast`, `structural_scenario`) incorporan restricciones lineales exactas sobre trayectorias y horizontes; las [curvas de rendimiento dinámicas Nelson–Siegel/Svensson](yield_curve.md) (`forecast_dns_contrast`, `DNSResult.forecast_contrast`) añaden intervalos de predicción gaussianos para diferenciales y medias de tasas con guardas de identificación; las [perturbaciones DSGE de orden superior](dsge_higher_order.md) rechazan derivadas indefinidas en estados estacionarios con cambio de régimen; el [monitor macroeconómico](macro_monitor.md) enmascara rutas de volúmenes montados en diagnósticos de conectores; y las compilaciones desde el código fuente adoptan metadatos de licencia SPDX PEP 639.

En 6.7.0, los [escenarios VAR](var_scenarios.md) (`conditional_forecast`, `structural_scenario`) incorporan trayectorias condicionales y contrafactuales estructurales; el [muestreador ARRW con restricciones de signo y cero](var_arrw.md) (`sign_zero_arrw`) añade pesos de importancia por elemento de volumen; los [conjuntos AR robustos a IV débiles para proxy-SVAR](proxy_svar_robust.md) (`proxy_svar_ar_set`) añaden intervalos de Anderson–Rubin; las [proyecciones locales bayesianas](bayesian_lp.md) (`bayesian_lp`) incorporan contracción jerárquica BLP; las [curvas de rendimiento dinámicas Nelson–Siegel/Svensson](yield_curve.md) (`fit_dns`, `forecast_dns`) añaden estimación y pronóstico de curvas de tasas; el [arnés offline de CI local](local_ci.md) (`tools/local_ci.py`) acelera la calificación local; el [servidor MCP](mcp_server.md) agrega `var_conditional_forecast` y `proxy_svar_ar_set`; y se corrigen el muestreo a priori SMC DSGE y el escalado log-ML en BVAR.

En 6.6.0, el [puente distribucional HANK](hank_distributional_bridge.md) (`bridge_hank_distributional`) conecta proyecciones locales distribucionales con cierres HANK de un activo; la [incidencia comercial dinámica](trade_reallocation_incidence.md) (`evaluate_transition_household_incidence`) añade bienestar EV/CV y costo de vida de Konus calibrado con ICIO de la OCDE; el [monitor de frescura macroeconómica](macro_monitor.md) (`run_macro_monitor`) automatiza auditorías offline-first con manifiestos SHA-256; y `puremacro.workbench`, la CLI (`workbench`, `hank-fiscal`, `robust-set`) y el [servidor MCP](mcp_server.md) agregan conjuntos robustos a identificación, paquetes HTML/ZIP bilingües y cuatro nuevas herramientas de solo lectura.
En 6.5.0, el [banco de trabajo y CLI](workbench_and_scorecards.md) incorporan `puremacro.workbench`, `puremacro.cli`, preflight de paneles, grillas de sensibilidad LP, tableros IRF/DSGE, lotes `CompositeTariffScenario` y diagnósticos de resolvedor; el [servidor MCP](mcp_server.md) expone herramientas de solo lectura por stdio; los [constructores de modelos](models.md) añaden cierres financiados `hank_fiscal`; las [proyecciones locales](lp.md) incorporan CCE Mean Group (`estimator="mean_group"`); y los flujos SMM soberanos y de escenarios comerciales refuerzan las guardas de Markov y convergencia.
En 6.4.0, el [informe fiscal](first_brief_fiscal.md) admite bases trimestrales propias, el [informe de frescura de conectores](CONNECTOR_HEALTH.md) audita procedencia y revisiones acotadas, las [proyecciones locales](lp.md) imponen contratos cronológicos y de especificación con IV de panel de efectos fijos bidireccionales, y se corrigen defectos numéricos y de datos (véanse los [avisos de corrección](ADVISORY.md)).
Desde 6.3.0, las [API de investigación](research_api.md) incorporan derivadas y continuación de equilibrios, SMM con incertidumbre de simulación e inferencia robusta a identificación, junto con [HANK experimental de segundo orden](hank_second_order.md).

Disponible desde 6.0.1 (introducido en la etiqueta fuente 6.0.0): [Diferenciación automática directa y protocolo de modelos diferenciables](autodiff_and_protocol.md), [SMC templado vectorizado](smc_inference.md), [HANK no lineal y riesgo agregado de segundo orden](hank_ssj_and_aggregate_risk.md), [Default soberano cuantitativo](sovereign_default.md), [Proyecciones locales distribucionales](distributional_lp.md) y [Redes de producción, IAM climático espacial y PolicyStudio](network_spatial_climate_iam.md).

También se incluye el desarrollo de ciclos anteriores: [flujos DSGE y elección del método](dsge_workflows.md), [modelos no lineales](dsge_nonlinear.md), [transiciones y anuncios](dsge_transitions.md) y [precisión local/global](dsge_global.md). Consulte los [límites de la inferencia experimental](dependence_bootstrap.md) y las [auditorías de resultados resueltos admitidos](result_audits.md). Si usa `STEADY_STATE()` en trayectorias no lineales, consulte el [aviso de corrección](ADVISORY.md) y vuelva a ejecutar los cálculos afectados.

La [edición bilingüe del curso `course-2026A-5.5.0`](https://github.com/jalonso1979/puremacro/blob/course-2026A-5.5.0/curso/notebooks/README.md)
fija `puremacro==5.5.0` y requiere **Python 3.12 o posterior**. Se ejecutaron los
72 cuadernos con el [wheel candidato documentado](https://github.com/jalonso1979/puremacro/blob/course-2026A-5.5.0/curso/validation/README.md),
datos congelados y respuestas de modelos de lenguaje en caché, incluidas las
secciones obligatorias de DP y texto. El [registro de publicación](https://github.com/jalonso1979/puremacro/releases/tag/v5.5.0)
verifica que el wheel publicado contiene los mismos archivos de ejecución. Los refrescos de datos y
los modelos locales en vivo siguen siendo opcionales y no formaron parte de
esa validación. Siga las instrucciones de la edición; la biblioteca conserva
el soporte de Python 3.11+.

## ¿Qué es puremacro?

`puremacro` reúne estimadores econométricos y modelos macroeconómicos cuantitativos
sobre NumPy, SciPy, pandas y Matplotlib, sin extensiones compiladas propias.
El destino soportado es una instalación local en una estación de trabajo.
El núcleo numérico también funciona bajo Pyodide / WebAssembly; los flujos en
navegadores y tabletas tienen soporte limitado por los formatos de archivo,
el acceso a la red y la capacidad de cómputo. Consulte la
[guía de ejecución](tablet.md) y el [estado de validación estructural](STRUCTURAL_VALIDATION_STATUS.md)
para conocer el alcance de la evidencia.

```mermaid
flowchart TD
    subgraph Core [Pyodide Core Stack: Python stdlib + NumPy, SciPy, pandas, Matplotlib]
        direction TB
        AD["puremacro._autodiff\n(DualArray & HyperDualArray Forward AD)"]
        PROTO["puremacro.core.protocol\n(DifferentiableModel & StateSpaceProtocol)"]
        AD --- PROTO
    end

    subgraph Econometrics [1. Econometric Engines]
        VAR["VAR, SVAR & FAVAR"]
        LP["Local Projections & Smooth LP"]
        DLP["Distributional & Quantile LP\n(distributional_lp.md)"]
        SMC["Vectorized Tempered SMC\n(smc_inference.md)"]
        DML["Double / Debiased ML & DiD"]
    end

    subgraph Structural [2. Structural Macro & Dynamic Programming]
        DSGE["DSGE Perturbation & OccBin"]
        SSJ["BlockDAG Sequence-Space Jacobians"]
        HANK["Nonlinear HANK & Aggregate Risk\n(hank_ssj_and_aggregate_risk.md)"]
        DP["Continuous DP, EGM & HJB/KFE"]
    end

    subgraph SpatialClimate [3. Sovereign, Spatial & Climate GE]
        SOV["Quantitative Sovereign Default\n(sovereign_default.md)"]
        NET["Baqaee-Farhi Production Networks"]
        SPAT["Dynamic Spatial Hat-Algebra"]
        IAM["Spatial Climate IAM & CBAM\n(network_spatial_climate_iam.md)"]
    end

    subgraph Studio [4. PolicyStudio & Reporting]
        GRID["CounterfactualGrid Scenarios"]
        AUDIT["Self-Auditing Verification Invariants"]
        HTML["Zero-Server HTML5 / SVG & LaTeX / Typst"]
    end

    PROTO --> Econometrics
    PROTO --> Structural
    PROTO --> SpatialClimate
    Econometrics & Structural & SpatialClimate --> Studio

    style Core fill:#f8f9fa,stroke:#495057,stroke-width:2px
    style Econometrics fill:#e9ecef,stroke:#343a40,stroke-width:2px
    style Structural fill:#dee2e6,stroke:#212529,stroke-width:2px
    style SpatialClimate fill:#ced4da,stroke:#212529,stroke-width:2px
    style Studio fill:#adb5bd,stroke:#212529,stroke-width:2px
```

### Subsistemas Clave

1. **Modelos DSGE Estructurales y Paridad con Dynare**:
   - **Analizador Nativo de Archivos `.mod` de Dynare y CLI `puremacro-dynare`**: Inspección del soporte de comandos, seguida de carga y resolución del subconjunto `.mod` admitido en Python puro ([Inspección y límites](dsge_mod_inspection.md)).
   - **Scores de Verosimilitud**: Recursión analítica de Kalman para parámetros estructurales en la verosimilitud estacionaria de primer orden soportada; las derivadas estructurales de entrada pueden usar diferencias finitas. NUTS también ofrece gradientes numéricos y suministrados por el usuario; la interfaz de estimación determina su selección y las alternativas automáticas ([Guía](dsge_estimation.md)).
   - **HMC y NUTS en Python Puro**: Monte Carlo Hamiltoniano con adaptación dual averaging de tamaño de paso, adaptación de masa diagonal y diagnósticos de convergencia $\hat{R}$ divididos, sin normalización por rangos.
   - **Política Discrecional Óptima vs Compromiso**: Iteraciones matriciales de Riccati de Dennis (2007) para política discrecional perfecta en el sentido de Markov frente a compromiso en perspectiva atemporal, descomponiendo los sesgos de inflación y estabilización.
   - **Modelado Híbrido DSGE-VAR**: Optimización de previas e identificación estructural DSGE-VAR($\lambda$) de Del Negro y Schorfheide (2004).
   - **Choques Anticipados de Noticias**: Aumento del espacio de estados con operadores nilpotentes que preservan la determinancia de Blanchard-Kahn.
   - **Filtrado No Lineal de Partículas y MS-DSGE**: Filtros de partículas bootstrap y auxiliares con volatilidad estocástica y soluciones racionales con cambio de régimen de Markov de Foerster et al. (2016) con GIRFs analíticas cerradas.
   - **Perturbación y Restricciones Ocasionalmente Activas**: Perturbación podada para modelos sin restricciones y OccBin lineal por partes para regímenes con restricciones activas ([Guía](dsge_build.md)). La función `solve_pruned_occbin` admite OccBin lineal, incluidos choques anticipados, y trayectorias de segundo orden sin restricciones activas con una sola innovación inicial; los episodios no lineales con restricciones activas y las innovaciones futuras anticipadas no lineales generan errores explícitos ([Límites soportados](dsge_higher_order.md)).

2. **Modelos de Agentes Heterogéneos (DP Declarativa y HANK)**:
   - **Modelos de Hogares como Ecuaciones**: Declare estados, decisiones, recompensas y restricciones con `dp.Model`, y elija VFI, EGM, HJB en tiempo continuo o una resolución de Krusell–Smith admitida ([Guía](dp.md)).
   - **HANK en el Espacio de Secuencias** (Auclert, Bardóczy, Rognlie y Straub 2021, *Econometrica*): Modelos de equilibrio general con mercados incompletos resueltos en $\mathcal{O}(T^3)$.
   - **Algoritmo de Noticias Falsas (Fake News)**: Cálculo acelerado $\mathcal{O}(T^2)$ de jacobianos de consumo en el espacio de secuencias mediante vectores de expectativa e identidades de acumulación.
   - **Puente HANK en Espacio de Secuencias**: Declaración directa del bloque `hetagent_block` en archivos `.mod` estándar de Dynare.
   - **Transferencias Fiscales Focalizadas**: Respuestas dinámicas de consumo y multiplicadores acumulados por deciles de riqueza.
   - **HJB en Tiempo Continuo**: Esquemas **implícitos** de M-matriz upwind en diferencias finitas de Achdou et al. (2022), la ecuación de Kolmogorov hacia adelante adjunta para la densidad estacionaria y el equilibrio general de Aiyagari en tiempo continuo.
   - **Transiciones No Lineales en HANK y Riesgo Agregado de 2.° Orden**: Jacobianos en espacio de secuencias de equilibrio general composables con `BlockDAG`, transiciones no lineales con actualizaciones Good Broyden y una demostración algebraica reducida de riesgo agregado con momentos prescritos ([Guía](hank_ssj_and_aggregate_risk.md)).

3. **Motores Econométricos y Proyecciones Locales**:
   - **`LPResult` Unificado**: Proyecciones locales estandarizadas (`lp_hac`, `lp_iv`, `lp_state_dep`, `panel_lp`) con errores estándar Newey-West HAC, fixed-$b$ y Driscoll-Kraay.
   - **Proyecciones Locales Distribucionales y por Cuantiles**: Funciones de respuesta a impulsos transversales de participaciones y cuantiles que satisfacen estrictamente la propiedad de suma exacta ($\sum \beta_b = 0$) con covarianza Driscoll–Kraay y puente estructural directo hacia modelos HANK con `HetBlock` ([Guía](distributional_lp.md)).
   - **Monte Carlo Secuencial (SMC) Templado y Vectorizado**: Esquemas adaptativos de templado $\phi_n$, mutaciones de Langevin/Hamiltoniano guiadas por el gradiente analítico y estimación de la densidad marginal de datos ($\ln p(Y)$) ([Guía](smc_inference.md)).
   - **SVAR y FAVAR**: Cholesky, Blanchard-Quah, restricciones de signo, restricciones narrativas de signo, instrumentos externos/proxy, max-share/noticias y VAR aumentado por factores.
   - **Diferencias en Diferencias Modernas**: Estimadores con adopción escalonada robustos a heterogeneidad en el tratamiento (Callaway y Sant'Anna, Sun y Abraham, Borusyak-Jaravel-Spiess, SDID, Honest DiD).
   - **Econometría Espacial y VAR Global**: Errores estándar Conley HAC, modelos autorregresivos espaciales (`sar`, `sem`, `sdm`), proyecciones locales espaciales y VAR Global de Pesaran (`var.gvar`).

4. **Suites de Política Macroeconómica Aplicada**:
   - **Default Soberano Cuantitativo y Paradas Repentinas**: Modelos de Arellano (2008) y Chatterjee–Eyigungor (2012) con deuda de largo plazo y choques de preferencias de valor extremo, restricciones de colateral de Mendoza (2010), descomposiciones de la estructura temporal de spreads y contrafactuales de reestructuración de deuda ([Guía](sovereign_default.md)).
   - **Postura Monetaria y Gráficos de Abanico**: Evaluación de la postura monetaria en tiempo real frente a reglas de Taylor contrafactuales, proyecciones en abanico y sentimiento textual en comunicados de bancos centrales ([Guía](notebooks.md)).
   - **Nowcasting en Tiempo Real y Descomposición de Noticias**: Modelos de factores dinámicos (DFM) de frecuencia mixta (Giannone, Reichlin y Small), tratamiento de extremos irregulares (ragged edges) y atribución de sorpresas de datos ([Guía](nowcast.md)).
   - **Riesgo Macroprudencial y Estabilidad Financiera**: Densidades condicionales skew-$t$ de Growth-at-Risk (GaR) y redes de desbordamiento de riesgo sistémico de Diebold-Yilmaz ([Guía](notebooks.md)).
   - **Política Fiscal y DSA Soberano**: Multiplicadores fiscales trimétodo y análisis estocástico de sostenibilidad de la deuda pública ante escenarios de estrés macroeconómico y climático.

5. **Ecosistema de Datos Globales y Paneles Modulares**:
   - **Microdatos de Encuestas**: Los lectores de ACS, CPS, SCF y ENIGH conservan el diseño muestral disponible en cada fuente; la interfaz común `MicroFrame` ofrece las estadísticas y estimaciones de incertidumbre admitidas ([Guía](micro_data.md)).
   - **Emisiones y Datos Climáticos**: Cuentas de emisiones y gases de efecto invernadero del Banco Mundial WDI y la OCDE SDMX a nivel internacional y sectorial ([Guía](data_ecosystem.md)).
   - **Balances Energéticos y Materias Primas**: Consumo de energía primaria, cuotas de generación limpia y suites ampliadas de precios de materias primas del Pink Sheet del Banco Mundial ([Guía](data_ecosystem.md)).
   - **Estabilidad Financiera Internacional**: Curvas de rendimiento soberano (10Y/2Y), tasas de política monetaria, brechas de crédito del BPI (BIS) y precios reales de vivienda ([Guía](data_ecosystem.md)).
   - **Constructores Modulares de Paneles**: Funciones de alto nivel `build_climate_panel` y `build_financial_panel` con armonización temporal automatizada (M$\to$Q, A$\to$Q).

6. **ML Causal, Agentes Heterogéneos en Tiempo Continuo y Tiempo Real Regional**:
   - **Aprendizaje Automático Doble / Desesgado**: Regresión parcialmente lineal de Chernozhukov et al. (2018) con puntajes ortogonales de Neyman-Robinson, validación cruzada por $K$ bloques y aprendices penalizados en NumPy puro: únicamente lasso y ridge, sin red elástica.
   - **HJB Implícito, KFE Adjunta y EG de Aiyagari Continuo**: Iteración de política sobre una M-matriz dispersa, una densidad estacionaria normalizada con pesos de cuadratura trapezoidal que integra a uno también en mallas no uniformes, y un bucle de equilibrio general cuyo indicador `converged` significa $|K^s - K^d| \le$ `tol_ge`.
   - **OccBin Multirrestricción**: $M \ge 2$ restricciones ocasionalmente activas simultáneas, con máscara de bits de régimen (el bit $k$ se activa cuando la restricción $k$ está activa) y no convergencia reportada como `converged=False` más una advertencia que nombra cada motivo ([Guía](dsge_build.md)).
   - **Inferencia con Instrumentos Débiles de Montiel Olea-Pflueger**: Valores críticos del estadístico $F$ efectivo a partir de la forma cerrada $\chi^2_{K,\,1-\alpha}(K/\tau)/K$, y conjuntos de Anderson-Rubin multiinstrumentales invertidos de forma exacta y no sobre una malla ([Guía](lp.md)).
   - **Conectores en Tiempo Real de América Latina**: Banco de México, INEGI, Banco Central do Brasil y Banco Central de Chile. Estas cuatro fuentes publican únicamente la edición vigente, así que su fecha de añada es la fecha de *captura* local y el historial de revisiones sólo se acumula con capturas repetidas en días distintos.

7. **Redes de Producción, Comercio Internacional e IAM Climático Espacial**:
   - **Redes de Producción e IAM Climático Espacial**: Agregación insumo-producto de segundo orden de Baqaee–Farhi, álgebra de cambios proporcionales (hat-algebra) dinámica de migración espacial de Caliendo–Parro–Rossi-Hansberg y modelo IAM climático multirregional con Mecanismos de Ajuste en Frontera por Carbono (CBAM) ([Guía](network_spatial_climate_iam.md)).
   - **Contrafactuales de Política**: Modelos comerciales de varios países y sectores con contabilidad de productor/comprador, recaudación fiscal explícita y un cierre de equilibrio explícito ([Guía](trade_accounting.md)).
   - **Datos OCDE Reproducibles**: La tabla OCDE ICIO incluida (edición 2023, año de referencia 2019) abarca los 19 países miembros del G20 más el resto del mundo y 20 secciones CIIU, con un script de reconstrucción y atribución a la fuente ([Datos y modelos](spatial_and_trade_ge.md)).
   - **Incidencia en los Hogares**: Comparaciones estáticas de bienestar EV/CV condicionadas a los precios de comprador, cambios de ingreso y transferencias fiscales suministrados; la demanda de los hogares no retroalimenta el equilibrio comercial ([Guía](trade_distributional.md)).

8. **Generación de Informes de Nivel de Publicación y PolicyStudio**:
   - **PolicyStudio Declarativo y HTML5 Interactivo Sin Servidor**: Matrices de escenarios contrafactuales con verificación automatizada de invariantes numéricos e informes visuales interactivos autocontenidos ([Guía](network_spatial_climate_iam.md)).
   - **Exportación para Manuscritos**: Exportación de tablas con calidad de imprenta directamente a **LaTeX** (`.to_latex()`), **Typst** (`.to_typst()`) y **Markdown** (`.to_markdown()`), con errores estándar y estrellas de significancia ([Guía](reporting.md)).

9. **Ejecución en Cualquier Dispositivo**:
   - Núcleo numérico compatible con Pyodide para cuadernos en el navegador, con soporte limitado en tabletas y navegadores ([Guía](tablet.md)), herramientas para descargar cómputo a Google Colab (`runtime.colab`), ejecución segmentada (`longrun`) y cartuchos portátiles `.pmz` (`pocket`).

10. **Motor de Diferenciación Automática Directa y Protocolo Unificado de Modelos Diferenciables**:
    - **Diferenciación Automática Directa**: Derivadas exactas de primer y segundo orden mediante `DualArray` y `HyperDualArray` a través de ufuncs de NumPy, resolución de sistemas lineales implícitos y ecuaciones de Sylvester sin dependencias de frameworks externos ([Guía](autodiff_and_protocol.md)).
    - **Protocolo Unificado `DifferentiableModel`**: Interfaz con gradientes DSGE nativos y DAG condicionales, demostraciones explícitas y errores para operaciones no implementadas ([Guía](autodiff_and_protocol.md)).

---

## Instalación

La orden al inicio instala el paquete básico. Las herramientas opcionales añaden
soporte para formatos de archivo y utilidades para cuadernos:

Los lectores de parquet y Excel (las lecciones ENOE del curso, `build_all`, el atlas de choques) necesitan los motores opcionales de formato de archivo:

```bash
pip install "puremacro[io]"
```

O con herramientas completas para cuadernos interactivos:

```bash
pip install "puremacro[notebooks]"
```

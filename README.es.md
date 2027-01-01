> 🇬🇧 [English](README.md) · 🇪🇸 Español

# puremacro

**Macroeconometría y modelos estructurales sobre el núcleo científico de Python.**

Estime efectos de política, compare modelos económicos y exporte resultados
para una nota de investigación o de política con NumPy, SciPy, pandas y
Matplotlib. El destino soportado es una instalación local en una estación de
trabajo; el núcleo numérico también funciona bajo Pyodide, con soporte limitado
en navegadores y tabletas.

Requiere Python 3.11 o posterior:

```bash
python -m pip install puremacro
```

## Un archivo de Dynare, cinco reglas de política monetaria

[Pruebe las cinco reglas](https://jalonso1979.github.io/puremacro/docs/assets/dynare.html#es) · [Descargue el programa de Python](https://jalonso1979.github.io/puremacro/docs/assets/run_policy.py) · [Cite PureMacro](https://doi.org/10.5281/zenodo.24791177)

¿Puede una respuesta más firme a la inflación llevar a una subida menor de la tasa de interés? Cambie un solo coeficiente y siga el resultado durante ocho trimestres. PureMacro resuelve el archivo `.mod` original en Python, sin MATLAB ni Octave.

```python
from importlib.resources import files
import puremacro as pm

model = files("puremacro.dsge") / "_references" / "nk_policy.mod"
study = pm.dynare(model)
print(study.stoch_simul.irfs["inflation_eps"].iloc[:8])
```

Para usar su propio archivo, empiece con `pm.dynare.inspect("modelo.mod")`. PureMacro reconoce un subconjunto de los comandos de Dynare. Para la calibración original, las 32 respuestas de este ejemplo coinciden con los resultados guardados de Dynare 7.2 con una diferencia absoluta menor de 10⁻¹².

Con **7.5.0** puede [elegir una cartera y medir el costo de las órdenes ejecutadas](https://jalonso1979.github.io/puremacro/docs/es/investment_research/) o [calibrar un modelo de hogares](https://jalonso1979.github.io/puremacro/docs/es/dp_economy/) para que reproduzca las horas trabajadas y la razón capital-producto. El ejemplo fiscal compara el pago de la deuda con impuestos a la nómina o con recortes de transferencias.

En **7.4.0** también puede medir los efectos de una reforma de pensiones por generación, combinar instrumentos externos y restricciones de signo en un VAR estructural y evaluar pronósticos con los datos disponibles en cada fecha.

**Cómo citar PureMacro**

Por favor, cite el proyecto e indique la versión que utilizó. [BibTeX](https://jalonso1979.github.io/puremacro/docs/assets/puremacro.bib) · [CITATION.cff](https://github.com/jalonso1979/puremacro/blob/v7.5.0/CITATION.cff)

> Alonso Ortiz, J. (2027). *puremacro: Macroeconometrics and structural modeling in Python* (versión 7.5.0) [Software]. Zenodo. <https://doi.org/10.5281/zenodo.24791177>

¿Le sirvió PureMacro? [Invíteme un café de US$1 por PayPal](https://jorgealonsoortiz.work/puremacro/#coffee).

| Comience por su tarea | Primeros pasos |
|---|---|
| **Analizar datos** | Estime un multiplicador del gasto público con el [informe fiscal](docs/es/first_brief_fiscal.md) o una respuesta a un choque con el [inicio rápido](docs/es/quickstart.md); luego explore las [fuentes de datos](docs/es/micro_data.md) y los [flujos de investigación](docs/es/research_workflows.md). |
| **Resolver modelos dinámicos** | [13 capítulos y tres ampliaciones con cuadernos ejecutables](docs/es/dynamic_models.md) sobre crecimiento, ahorro, Dynare, hogares heterogéneos, pensiones, HANK y estimación estructural. [Compare cuatro métodos](docs/es/methods_lab.md) · [Valide su modelo](docs/es/model_validation.md) |
| **Simular políticas** | Declare un modelo de hogares con [programación dinámica](docs/es/dp.md), estudie la [transmisión monetaria](docs/es/monetary_transmission.md), construya un [contrafactual comercial](docs/es/trade_accounting.md) o lea el [informe de política sobre riesgo soberano](docs/es/brief_sovereign_risk.md). |
| **Redactar un informe de política** | Ejecute un [experimento arancelario con datos públicos](docs/es/first_brief_tariffs.md) y lea los efectos de bienestar nacionales y por hogares. |
| **Aprender o enseñar** | Elija una [ruta de cuadernos](docs/es/notebooks.md) o consulte las [diapositivas (`Slides 1`–`8`) y materiales de réplica de Macroeconomía Avanzada](curso/README.md). |

**Guía de versiones:** Este código corresponde a **7.5.0**. Consulte las distribuciones disponibles en [PyPI](https://pypi.org/project/puremacro/) y compruebe su versión con `python -c "import puremacro as pm; print(pm.__version__)"`.

Si su modelo DSGE tiene choques correlacionados o expresiones no lineales con adelantos de dos o más periodos, [revise qué resultados debe recalcular](docs/es/research_reliability.md).

**Flujos de trabajo destacados:** [un modelo, varios métodos de solución](docs/es/dsge_workflows.md): programas `.mod` ordenados, transiciones no lineales, comparaciones de políticas locales/globales y ocho mazos MAV (`Slides 1`–`Slides 8`) con scripts reproducibles en Python. Esta versión también incluye [DP en archivos `.mod`](docs/es/dp_modfiles.md), [estudios reproducibles](docs/es/studies.md) y [ecuaciones HANK editables](docs/es/hank_model_closure.md) en 7.3.0.

**Novedades de 7.1.0.** [Compare cuatro métodos](docs/es/methods_lab.md) y [compruebe la precisión](docs/es/model_validation.md) al refinar la malla. Si su archivo de Dynare usa `predetermined_variables`, retire cualquier ajuste manual que compensara el tratamiento anterior de las fechas y [verifique las respuestas](docs/es/dsge_parity_surface.md).

Consulte las [pruebas recomendadas y próximos hitos](docs/es/research_reliability.md) y la [guía de actualización a 7.0.0](docs/es/1.0_path.md).

En 7.0.0, los [escenarios VAR](docs/es/var_scenarios.md) (`LinearPathCondition`, `conditional_forecast`, `structural_scenario`) incorporan restricciones lineales exactas sobre trayectorias y horizontes; las [curvas de rendimiento dinámicas Nelson–Siegel/Svensson](docs/es/yield_curve.md) (`forecast_dns_contrast`, `DNSResult.forecast_contrast`) añaden intervalos de predicción gaussianos para diferenciales y medias de tasas con guardas de identificación; las [perturbaciones DSGE de orden superior](docs/es/dsge_higher_order.md) rechazan derivadas indefinidas en estados estacionarios con cambio de régimen; el [monitor macroeconómico](docs/es/macro_monitor.md) enmascara rutas de volúmenes montados en diagnósticos de conectores; y las compilaciones desde el código fuente adoptan metadatos de licencia SPDX PEP 639.

En 6.7.0, los [escenarios VAR](docs/es/var_scenarios.md) (`conditional_forecast`, `structural_scenario`) incorporan trayectorias condicionales y contrafactuales estructurales; el [muestreador ARRW con restricciones de signo y cero](docs/es/var_arrw.md) (`sign_zero_arrw`) añade pesos de importancia por elemento de volumen; los [conjuntos AR robustos a IV débiles para proxy-SVAR](docs/es/proxy_svar_robust.md) (`proxy_svar_ar_set`) añaden intervalos de Anderson–Rubin; las [proyecciones locales bayesianas](docs/es/bayesian_lp.md) (`bayesian_lp`) incorporan contracción jerárquica BLP; las [curvas de rendimiento dinámicas Nelson–Siegel/Svensson](docs/es/yield_curve.md) (`fit_dns`, `forecast_dns`) añaden estimación y pronóstico de curvas de tasas; el [arnés offline de CI local](docs/es/local_ci.md) (`tools/local_ci.py`) acelera la calificación local; el [servidor MCP](docs/es/mcp_server.md) agrega `var_conditional_forecast` y `proxy_svar_ar_set`; y se corrigen el muestreo a priori SMC DSGE y el escalado log-ML en BVAR.

En 6.6.0, el [puente distribucional HANK](docs/es/hank_distributional_bridge.md) (`bridge_hank_distributional`) conecta proyecciones locales distribucionales con cierres HANK de un activo; la [incidencia comercial dinámica](docs/es/trade_reallocation_incidence.md) (`evaluate_transition_household_incidence`) añade bienestar EV/CV y costo de vida de Konus calibrado con ICIO de la OCDE; el [monitor de frescura macroeconómica](docs/es/macro_monitor.md) (`run_macro_monitor`) automatiza auditorías offline-first con manifiestos SHA-256; y `puremacro.workbench`, la CLI (`workbench`, `hank-fiscal`, `robust-set`) y el [servidor MCP](docs/es/mcp_server.md) agregan conjuntos robustos a identificación, paquetes HTML/ZIP bilingües y cuatro nuevas herramientas de solo lectura.
En 6.5.0, el [banco de trabajo y CLI](docs/es/workbench_and_scorecards.md) incorporan `puremacro.workbench`, `puremacro.cli`, preflight de paneles, grillas de sensibilidad LP, tableros IRF/DSGE, lotes `CompositeTariffScenario` y diagnósticos de resolvedor; el [servidor MCP](docs/es/mcp_server.md) expone herramientas de solo lectura por stdio; los [constructores de modelos](docs/es/models.md) añaden cierres financiados `hank_fiscal`; las [proyecciones locales](docs/es/lp.md) incorporan CCE Mean Group (`estimator="mean_group"`); y los flujos SMM soberanos y de escenarios comerciales refuerzan las guardas de Markov y convergencia.
En 6.4.0, el [informe fiscal](docs/es/first_brief_fiscal.md) admite bases trimestrales propias, el [informe de frescura de conectores](docs/es/CONNECTOR_HEALTH.md) audita procedencia y revisiones acotadas, las [proyecciones locales](docs/es/lp.md) imponen contratos cronológicos y de especificación con IV de panel de efectos fijos bidireccionales, y se corrigen defectos numéricos y de datos (véanse los [avisos de corrección](docs/es/ADVISORY.md)).
Desde 6.3.0, las [API de investigación](docs/es/research_api.md) incorporan derivadas y continuación de equilibrios, SMM con incertidumbre de simulación e inferencia robusta a identificación, junto con [HANK experimental de segundo orden](docs/es/hank_second_order.md).

Los nuevos flujos DSGE comparten [ecuaciones no lineales](docs/es/dsge_nonlinear.md)
entre [transiciones y anuncios](docs/es/dsge_transitions.md) y
[comparaciones de políticas locales y globales](docs/es/dsge_global.md).
Los [cuadernos bilingües archivados T02_A–D](https://github.com/jalonso1979/puremacro/blob/v5.7.1/curso/notebooks/README.md) fijan el código,
los auxiliares y los modelos al tag `v5.7.1`. Su evidencia de ejecución cubre Python local.

Desde 5.5.0: [inspección de `.mod` sin ejecución numérica y ejecución ordenada opcional](docs/es/dsge_mod_inspection.md),
y [auditorías de resultados resueltos admitidos](docs/es/result_audits.md).
La inspección comprueba sintaxis y soporte de comandos sin resolver el modelo.
Las auditorías separan la convergencia de la evidencia sobre ecuaciones,
Euler/KKT y distribuciones, e identifican casos no admitidos o no comprobados.
Ninguna establece validez económica. Si usa `STEADY_STATE()` en trayectorias
no lineales, consulte el [aviso de corrección](docs/es/ADVISORY.md) y vuelva
a ejecutar los cálculos afectados.

La [edición bilingüe del curso `course-2026A-5.5.0`](https://github.com/jalonso1979/puremacro/blob/course-2026A-5.5.0/curso/notebooks/README.md)
fija `puremacro==5.5.0` y requiere **Python 3.12 o posterior**. Se ejecutaron los
72 cuadernos con el [wheel candidato documentado](https://github.com/jalonso1979/puremacro/blob/course-2026A-5.5.0/curso/validation/README.md),
datos congelados y respuestas de modelos de lenguaje en caché, incluidas las
secciones obligatorias de DP y texto. El [registro de publicación](https://github.com/jalonso1979/puremacro/releases/tag/v5.5.0)
verifica que el wheel publicado contiene los mismos archivos de ejecución. Los refrescos de datos y
los modelos locales en vivo siguen siendo opcionales y no formaron parte de
esa validación. Siga las instrucciones de la edición; la biblioteca conserva
el soporte de Python 3.11+.

**Novedades de 7.3.0.** [Inspeccione y ejecute un archivo de Dynare](docs/es/dynare_migration.md) en Python puro con `pm.dynare("modelo.mod")`, sin requerir MATLAB ni GNU Octave. Consulte [los comandos y funciones compatibles](docs/es/dynare_port.md). Aplique [proyección](docs/es/dsge_methods.md) sin alterar las ecuaciones, [estudie la inversión irreversible](docs/es/occbin_mod.md) y [compare métodos](docs/es/method_comparison.md). Para los hogares, [escriba la ecuación de Bellman una vez](docs/es/dp_unified.md) y elija VFI, iteración de políticas o EGM. [Archivos originales de Dynare](docs/es/dynare_examples.md).

También puede compilar funciones escalares auxiliares, identificar las fechas en que se activan [múltiples restricciones de OccBin](docs/es/occbin_mod.md) y [estimar con verosimilitud difusa y varias cadenas](docs/es/dynare_posterior.md) a partir del CSV declarado.

Los [veintiún ejercicios de investigación](docs/es/dynamic_models.md) (D a X) forman parte de 7.3.0. De D a I se estudian refinamiento numérico, tipos de paciencia, descomposiciones históricas de Smets–Wouters, sorpresas monetarias, oferta laboral y jacobianos de equilibrio. De J a M se estudian dos activos, verosimilitud, liquidez y noticias monetarias. De N a Q se añaden transiciones HANK, ciclo de vida, estimación bayesiana y un panel de hogares. De R a T se estudian el [financiamiento de las pensiones](docs/es/pension_budget.md), el [equilibrio general](docs/es/pension_ge.md) y los [pronósticos de un modelo estructural](docs/es/structural_posterior.md). U sigue a [las cohortes durante una reforma](docs/es/pension_transition.md). V [estima una economía de hogares con datos de Estados Unidos](docs/es/ha_estimation.md) y mide los errores en la distribución de la riqueza. W [compara reformas en distintas mallas](docs/es/pension_refinement.md). X [incorpora diferencias de paciencia y riesgo empresarial](docs/es/business_risk.md) y contrasta el modelo con la SCF de 2022.

## Inicio rápido y ejemplos desarrollados

`puremacro` utiliza convenciones de parámetros comunes (`lags`, `horizon`, `ci`), objetos de resultado dataclass congelados, visualización (`.plot()`) y exportación directa para publicación (`.to_latex()`, `.to_typst()`, `.to_markdown()`). Comience con el ejemplo de proyecciones locales; los siguientes introducen modelos estructurales y flujos más amplios.

### 1. Proyecciones Locales (LP) y Exportación para Publicación
```python
import numpy as np
import pandas as pd
from puremacro.lp import lp_hac

# Serie de tiempo macroeconómica sintética
rng = np.random.default_rng(42)
T = 200
shock = rng.standard_normal(T)
gdp = np.cumsum(0.7 * shock + 0.3 * rng.standard_normal(T))
df = pd.DataFrame({"gdp": gdp, "shock": shock})

# API unificada: horizonte, retardos, nivel de confianza
res = lp_hac(df, y="gdp", x="shock", horizon=12, lags=4, ci=0.90)

# Visualización instantánea
res.plot(title="Respuesta del PIB ante Choque de Política")

# Exportación directa a LaTeX o Typst para tu artículo
print(res.to_latex())
print(res.to_typst())
```

### 2. DSGE de Segundo Orden y Paridad con Dynare
Resuelve modelos DSGE no lineales hasta segundo orden con poda (*pruning*) de Kim, Kim, Schaumburg y Sims (2008), términos cruzados ($g_{xu}, g_{uu}$), corrección por riesgo ($g_{\sigma\sigma}$) y reglas de decisión compatibles con `oo_.dr`:
```python
from puremacro.dsge import load_mod

# 1. Un archivo .mod de Dynare: una ruta o, como aquí, el propio texto
rbc_mod = """
var c k a;
varexo eps;
parameters alpha beta delta gamma rho;

alpha = 0.30;
beta  = 0.99;
delta = 0.025;
gamma = 1.0;
rho   = 0.80;

model;
  c^(-gamma) = beta * c(+1)^(-gamma) * (alpha * exp(a(+1)) * k^(alpha - 1.0) + 1.0 - delta);
  k = exp(a) * k(-1)^alpha - c + (1.0 - delta) * k(-1);
  a = rho * a(-1) + eps;
end;

initval;
  k = 38.0;
  a = 0.0;
  c = 2.0;
end;

shocks;
  var eps; stderr 0.01;
end;
"""
model = load_mod(rbc_mod)   # LinearModel de primer orden (load_mod(rbc_mod, order=2) va directo al segundo orden)

# 2. Resolver la perturbación de segundo orden con poda
sol = model.solve(order=2)

# 3. Reglas de decisión al estilo Dynare (oo_.dr)
print(sol.oo_dr["ghx"])   # transición de estados de primer orden
print(sol.oo_dr["ghxx"])  # curvatura de segundo orden
print(sol.oo_dr.summary())

# 4. Momentos teóricos analíticos y descomposición de varianza
mom = sol.theoretical_moments()
print(mom.summary())
print(mom.to_latex())
```

### 3. Estimación Bayesiana de DSGE vía NUTS
Estime un modelo DSGE con el algoritmo No-U-Turn Sampler (NUTS). La recursión
analítica del score de Kalman admite parámetros estructurales en la
verosimilitud estacionaria de primer orden soportada; las derivadas
estructurales que recibe pueden calcularse por diferencias finitas. También
hay gradientes numéricos y gradientes suministrados por el usuario. La
[guía de estimación](docs/es/dsge_estimation.md) detalla la selección de
gradientes, las alternativas automáticas y los diagnósticos:
```python
from puremacro.dsge import load_mod, GammaPrior

# Cargar modelo DSGE neokeynesiano de 3 ecuaciones con choque de demanda AR(1)
mod_text = """
var y pi i d; varexo eps_d eps_m;
parameters sigma kappa phi_pi rho_d;
sigma = 1.0; kappa = 0.1; phi_pi = 1.5; rho_d = 0.5;
model;
  y = y(+1) - (1/sigma) * (i - pi(+1)) + d;
  pi = 0.99 * pi(+1) + kappa * y;
  i = phi_pi * pi + eps_m;
  d = rho_d * d(-1) + eps_d;
end;
"""
model = load_mod(mod_text)

# Simular series observables sintéticas
sim = model.simulate(periods=100, seed=42)
data = sim[["y", "pi"]]

# Estimación bayesiana con NUTS para este modelo de primer orden
res = model.estimate(
    data,
    varobs=["y", "pi"],
    priors={"sigma": GammaPrior(1.0, 0.2), "kappa": GammaPrior(0.1, 0.05)},
    method="nuts",
    n_draws=200,
    burn_in=100,
    n_chains=2,
    seed=42,
)
print(res.summary())
```

### 4. Puente Espacio-Secuencia para Agentes Heterogéneos (HANK)
Acopla bloques microeconómicos de hogares con heterogeneidad (`hetagent_block; ... end;`) con el cierre neokeynesiano agregado integrado en archivos `.mod` de Dynare utilizando el método de Jacobianos en espacio-secuencia de Auclert et al. (2021). El bloque `model;` se analiza y se conserva en `HANKModel.dag` para inspección, pero no se resuelve: el puente cierra todos los backends de hogares con su curva de Phillips y su regla de Taylor integradas sobre los parámetros declarados `beta`, `kappa`, `phi_pi` y la trayectoria del choque monetario `magnitude * rho**t`, y el argumento `shock` solo etiqueta el resultado (`shock_name`, más una columna de `transition_paths` con la trayectoria monetaria cuando el nombre es un `varexo` declarado); para cambiar el cierre, cambie los parámetros, no las ecuaciones:
```python
# requires: numpy scipy
from puremacro.dsge import solve_hank_bridge

hank_mod = """
var Y C r pi i; varexo eps_m;
parameters beta gamma r_ss phi_pi kappa;
beta = 0.985; gamma = 1.0; r_ss = 0.01; phi_pi = 1.5; kappa = 0.1;

hetagent_block;
  model = one_asset_hank;
  n_a = 50; a_max = 30.0; borrowing_limit = 0.0; grid = hyperbolic;
end;

model;
  Y = C;
  pi = beta * pi(+1) + kappa * Y;
  i = r_ss + phi_pi * pi + eps_m;
  r = i - pi(+1);
end;
"""
# Simulación en una línea ante choque monetario expansivo (-25 pb)
res = solve_hank_bridge(hank_mod, shock="eps_m", magnitude=-0.0025, horizon=40)
print(res.summary())
```

### 5. Descarga de Cómputo desde Juno / iPad hacia Google Colab
Cuando trabajes en un iPad o en sesiones cliente de Pyodide con límites de memoria o CPU, descarga tareas intensivas a Google Colab sin fricción:
```python
from puremacro.runtime.colab import (
    generate_colab_notebook,
    show_colab_offload_dialog,
    load_colab_result,
)

# 1. Empaqueta la tarea pesada en un cuaderno autocontenido (con celdas de autenticación
#    y montaje de Drive). La variable `result` de la tarea se exporta como cartucho .pmz.
nb = generate_colab_notebook(
    """
from puremacro.dsge import estimate_sw07
result = estimate_sw07(n_draws=10000, n_chains=4)
""",
    mount_drive=True,
    save_path="sw07_offload.ipynb",
    output_filename="sw07_posterior.pmz",
)

# 2. Muestra las instrucciones (tarjeta HTML en Juno / Jupyter, texto en la terminal)
show_colab_offload_dialog("sw07_offload.ipynb")

# 3. Cuando el cartucho vuelva desde Google Drive, cárgalo en la sesión local:
#    posterior = load_colab_result("sw07_posterior.pmz")
```

### 6. Programación Dinámica Continua y Métodos de Proyección
Resuelve modelos de programación dinámica en espacios de estados continuos mediante colocación polinomial ortogonal de Chebyshev o proyección de Galerkin con elementos finitos y complementariedad NCP de Fischer-Burmeister:
```python
from puremacro.vfi import CollocationProblem, solve_collocation

# Modelo neoclásico de crecimiento continuo: u(c)=ln(c), f(k)=k^alpha, delta=1.0
alpha, beta, delta = 0.36, 0.96, 1.0
k_ss = (alpha * beta) ** (1.0 / (1.0 - alpha))
domain = (0.5 * k_ss, 1.5 * k_ss)

prob = CollocationProblem(
    domain=domain,
    orders=7,
    method="euler",
    params={"alpha": alpha, "delta": delta},
    beta=beta,
)
sol = solve_collocation(prob)
print(f"Colocación convergente: {sol.converged}")
print(f"Política en estado estacionario: {sol.policy(k_ss):.4f}")
```

### 7. Deep Macro y Redes Neuronales Informadas por la Física
Resuelve modelos de equilibrio general dinámico continuo en ultra alta dimensión (10 o más estados continuos) mediante Redes Neuronales Informadas por la Física (PINNs) entrenadas a lo largo de trayectorias ergódicas simuladas en NumPy puro:
```python
from puremacro.vfi import DeepMacroModel, solve_deep_macro

# Modelo de acumulación de capital dinámico para 10 países (10 variables de estado continuo)
model = DeepMacroModel.multi_country_growth(
    n_countries=10, alpha=0.36, beta=0.96, delta=0.08, gamma=2.0,
)

# Resolver en NumPy puro mediante muestreo por trayectorias ergódicas (Maliar et al. 2021)
sol = solve_deep_macro(
    model=model,
    hidden_dims=(32, 32),
    n_epochs=20,
    batch_size=64,
    trajectory_length=200,
    seed=42,
    verbose=False,
)
print(f"PINN convergente: {sol.converged}")
print(f"Pérdida final de entrenamiento: {sol.loss_history[-1]:.4e}")
```

### 8. Economía Espacial Cuantitativa
Evalúa los efectos de equilibrio general sobre el bienestar, los flujos comerciales y los salarios reales ante cambios en los costos bilaterales de comercio e inversiones en infraestructura de transporte:
```python
import numpy as np
from puremacro.spatial import AllenArkolakisModel

# Modelo continuo de geografía económica de 3 regiones (Norte, Sur, Este)
coords = np.array([[45.0, -93.0], [30.0, -90.0], [40.7, -74.0]])
model = AllenArkolakisModel.from_coordinates(
    coords,
    region_names=["Norte", "Sur", "Este"],
    theta=4.0,
    alpha=0.08,
    beta=-0.35,
    total_population=100.0,
)

# Simular inversión en infraestructura reduciendo la fricción bilateral en un 20%
res = model.simulate_infrastructure_shock(origin="Norte", destination="Sur", cost_reduction=0.20)
print(f"GE espacial convergente: {res.converged}")
print(f"Variación del bienestar agregado: {res.welfare_pct:+.4f}%")
```

### 9. Aprendizaje Automático Doble / Desesgado
Estime un efecto de tratamiento con controles macroeconómicos de alta dimensión mediante la regresión parcialmente lineal de Chernozhukov et al. (2018): puntajes ortogonales de Robinson con validación cruzada por bloques, aprendices penalizados en NumPy puro y objetos de resultado que exportan a LaTeX, Typst y Markdown. Los aprendices son **únicamente lasso y ridge**; no hay aprendiz de red elástica:
```python
import numpy as np
from puremacro.causal import dml_plr

# 500 observaciones, 50 controles; el efecto de tratamiento verdadero es 1.5.
rng = np.random.default_rng(0)
n, p = 500, 50
X = rng.normal(size=(n, p))
beta = np.r_[1.0, 0.5, 0.25, np.zeros(p - 3)]
D = X @ beta + rng.normal(size=n)
Y = 1.5 * D + X @ beta + rng.normal(size=n)

res = dml_plr(Y, D, X, n_folds=5, learner="lasso")
print(f"theta = {res.theta:.4f}  ee = {res.se:.4f}")
print(f"IC 95% = [{res.ci_lower:.4f}, {res.ci_upper:.4f}]")
# theta = 1.4959  ee = 0.0485
# IC 95% = [1.4009, 1.5909]
```
La clase tras `dml_plr` es `DoubleMLPLR`. Entradas con NaN o infinitos, más bloques que
observaciones y arreglos de más de dos dimensiones generan `ValueError`; un bloque de
entrenamiento con `n_train <= p + 1` emite un `UserWarning` en lugar de devolver una
estimación silenciosamente no identificada. Un aprendiz pasado como instancia se copia
en profundidad por bloque, de modo que los bloques nunca comparten estado ajustado, y
`.to_latex()` compila sólo con `booktabs`.

### 10. HJB Implícito en Tiempo Continuo, KFE Adjunta y EG de Aiyagari
Resuelva el sistema implícito de M-matriz *upwind* de Achdou, Han, Lasry, Lions y Moll (2022), luego la ecuación de Kolmogorov hacia adelante adjunta para la densidad estacionaria en la misma malla y, finalmente, el equilibrio general de Aiyagari en tiempo continuo:
```python
from puremacro.vfi import solve_hjb_achdou, solve_aiyagari_continuous_hjb

# HJB implícito con cambio de ingreso de Poisson de dos estados (lambda = 0.1 por
# defecto), más la densidad estacionaria g(a, z) de la KFE adjunta en la misma malla.
sol = solve_hjb_achdou(r_rate=0.03, w_rate=1.0, rho_val=0.05, Na=200, a_max=20.0)
print(f"Iteraciones HJB: {sol.n_iter}   |masa - 1| = {sol.mass_residual:.1e}")
print(f"g_dist es una densidad de forma {sol.g_dist.shape} (masa por unidad de a)")

# `converged` significa |K^s - K^d| <= tol_ge, y tol_ge gobierna el bucle de EG.
ge = solve_aiyagari_continuous_hjb(Na=120, a_max=20.0, tol_ge=1e-4)
print(f"EG convergente: {ge.converged}   r* = {ge.r_star:.6f}   K* = {ge.K_star:.4f}")
print(f"|K^s - K^d| = {abs(ge.excess_capital):.2e} <= tol_ge = 1e-4")
# Iteraciones HJB: 9   |masa - 1| = 0.0e+00
# g_dist es una densidad de forma (200, 2) (masa por unidad de a)
# EG convergente: True   r* = 0.020571   K* = 5.9977
# |K^s - K^d| = 2.41e-07 <= tol_ge = 1e-4
```
`g_dist` es una **densidad**, no masa nodal: en una malla `a_grid` no uniforme la masa
del nodo se divide entre el ancho de la celda, de modo que `sum_i g_i w_i = 1` con los
pesos de cuadratura trapezoidal `w`. El cambio de Poisson entre los estados de `e_grid`
es nuevo en 3.4: el solver explícito de 3.3.0 tenía los mismos dos estados de ingreso
pero ningún término de cambio, de modo que eran problemas independientes de ingreso
determinista.

### 11. Inferencia con Instrumentos Débiles de Montiel Olea-Pflueger
`lp_iv` informa el estadístico F efectivo con sus valores críticos e invierte el conjunto de Anderson-Rubin de forma exacta en lugar de recorrer una malla fija: el límite de cola en forma cerrada lo clasifica como intervalo acotado, dos semirrectas, toda la recta o vacío, y los extremos son raíces de Brent (una cuadrática en forma cerrada cuando hay un solo instrumento):
```python
import numpy as np
import pandas as pd
from puremacro.lp import lp_iv
from puremacro.lp.iv import mop_critical_values

# La forma cerrada tras la tabla MOP: cv = chi2_{K, 1-alpha}(K / tau) / K.
cv10, cv20 = mop_critical_values(1)
print(f"K=1: sesgo máximo del 10% {cv10:.2f}, del 20% {cv20:.2f}")

rng = np.random.default_rng(7)
T = 240
z1, z2 = rng.normal(size=T), rng.normal(size=T)
u = rng.normal(size=T)
x = 0.8 * z1 + 0.5 * z2 + u
y = np.cumsum(0.4 * x + u + rng.normal(size=T))
df = pd.DataFrame({"y": y, "x": x, "z1": z1, "z2": z2})

res = lp_iv(df, y="y", x="x", z=["z1", "z2"], horizon=3, weak_iv_robust=True)
print(res[["h", "beta", "se", "mop_f", "ar_lo", "ar_hi", "ar_set_type"]]
      .round(3).to_string(index=False))
# K=1: sesgo máximo del 10% 23.11, del 20% 15.06
#  h  beta    se  mop_f  ar_lo  ar_hi ar_set_type
#  0 0.347 0.123 89.978  0.095  0.546     bounded
#  1 0.155 0.187 88.555 -0.257  0.495     bounded
#  2 0.186 0.244 84.872 -0.188  0.481     bounded
#  3 0.093 0.260 81.220 -0.481  0.548     bounded
```
Los errores son robustos a heterocedasticidad y autocorrelación (Newey-West con el ancho
de banda del horizonte). **`lp_iv` no tiene argumento de conglomerados: ni el F efectivo
que informa ni el conjunto de Anderson-Rubin que invierte son robustos a
conglomerados.** Sólo `inference.weak_iv.olea_pflueger_f(x, z, cluster=...)` acepta
conglomerados, y devuelve únicamente el F efectivo: no hay ningún conjunto de confianza
robusto a conglomerados.

### 12. Datos Macroeconómicos en Tiempo Real de América Latina
Banco de México, INEGI, Banco Central do Brasil y Banco Central de Chile se suman a los proveedores en tiempo real. El catálogo, los identificadores de serie y la semántica de las añadas se resuelven sin conexión, antes de cualquier solicitud:
```python
from puremacro.fetch.realtime import (
    available_providers, vintage_catalog, resolve_series, VINTAGE_SEMANTICS,
)

print(available_providers())

cat = vintage_catalog()
latam = cat[cat["provider"].isin(["banxico", "inegi", "bcb", "bcch"])]
print(latam.query("variable == 'cpi'")[["provider", "country", "series_id", "freq"]]
           .to_string(index=False))
print(resolve_series("banxico", "MEX", "cpi"))
print(VINTAGE_SEMANTICS["bcch"][:82])
# ['alfred', 'banxico', 'bcb', 'bcch', 'bundesbank', 'ecb_rtd', 'inegi', 'oecd_stes', 'ons', 'statcan']
# provider country            series_id freq
#  banxico     MEX                  SP1    M
#      bcb     BRA                  433    M
#     bcch     CHL F074.IPC.IND.Z.Z.C.M    M
#    inegi     MEX               628197    M
# SP1
# Banco Central de Chile Base de Datos Estadísticos (SIETE API). Upstream overwrites
```
**Estas cuatro fuentes publican únicamente la edición vigente de cada serie, así que su
fecha de añada es la fecha de *captura* local: el día en que esta máquina descargó la
serie y la almacenó.** El historial de revisiones, por tanto, sólo se acumula con
capturas repetidas en días distintos; no es un archivo de publicaciones como ALFRED o el
libro del ONS. Las entradas del catálogo que no pudieron confirmarse contra la API en
vivo están marcadas con `VERIFY_ONLINE`.

---

## Contenido

**Econometría central**

- **VAR** — mínimos cuadrados ordinarios en forma reducida, BVAR (Minnesota), VECM (Engle-Granger / Johansen), TVP-VAR, VAR de panel; FRI / FEVD / GFEVD; bandas de confianza mediante bootstrap de residuos, por bloques, por bloques móviles y wild bootstrap.
- **Identificación de SVAR** (`var.identify.*`) — Cholesky, Blanchard-Quah, restricciones de signo (Rubio-Ramirez-Waggoner-Zha), restricciones de signo y cero (Arias-Rubio Ramirez-Waggoner), bandas robustas a las restricciones de signo (Giacomini-Kitagawa), variables proxy / instrumentos externos, máxima participación espectral / noticias, heterocedasticidad (Rigobon), no gaussiano (Lanne-Meitz-Saikkonen). Todos los estimadores públicos devuelven objetos `…Result` de tipo dataclass congelado.
- **Proyecciones locales** (`lp.*`) — LP-HAC para un solo país, LP-IV, LP con retardos aumentados (Montiel Olea-Plagborg-Møller 2021), LP de panel con errores estándar agrupados / Driscoll-Kraay, LP dependiente del estado, LP suavizada (B-splines de Barnichon-Brownlees), LP asimétrica (Tenreyro-Thwaites), LP-GARCH en estado, LP-GARCH en media, grupo medio, CCE, LP cuantílica.
- **Inferencia** (`inference.*`) — MCO con HAC central, Newey-West, Kiefer-Vogelsang de b fijo, Driscoll-Kraay; diagnósticos de instrumentos débiles (Cragg-Donald, Kleibergen-Paap, Anderson-Rubin, Montiel Olea-Pflueger); Hansen-J / Stock-Yogo para sobreidentificación; CD de Pesaran, homogeneidad de pendientes de Swamy, quiebres estructurales de Quandt-Andrews, curvas de especificación.
- **Otros estimadores** — índice de derrame de Diebold-Yilmaz; comparación de pronósticos Diebold-Mariano / Giacomini-White y evaluación de pronósticos en densidad (CRPS, log-score); quiebres de Bai-Perron; pruebas de raíz unitaria (ADF, KPSS, PP, Zivot-Andrews); solver QZ de Klein para DSGE lineales y perturbación de segundo orden con poda de Kim et al. (2008), términos cruzados y paridad con Dynare `oo_.dr` (`dsge.dynare`).
- **Macrofinanzas** (`asset_pricing.*`) — rendimientos y riesgo (Sharpe con error estándar HAC de Lo, caídas máximas), VaR/ES con pruebas retrospectivas de Kupiec/Christoffersen, pruebas de serie temporal GRS y Wald HAC, Fama-MacBeth con errores de Shanken, GMM del SDF lineal, distancia de Hansen-Jagannathan y CCAPM de Hansen-Singleton, sobre el motor GMM público `inference.gmm`; los datos de Ken French y FRED se descargan, nunca se incluyen; véase `docs/es/asset_pricing.md`. Las herramientas experimentales añaden evaluación histórica de carteras con rezagos y costes, asignación restringida, indicadores técnicos, fundamentos fechados y DCF, y dinámica de creencias de Brock–Hommes; véase la [guía bilingüe](docs/es/investment_research.md).

**Métodos de frontera (2.3)**

- **Restricciones narrativas de signo** (`var.identify.identify_narrative_sign`) — Antolín-Díaz y Rubio-Ramírez (2018): restricciones de signo del choque y de contribución histórica con pesos de importancia; véase `docs/es/narrative_sign_svar.md`.
- **DiD honesto** (`did.honest_did`) — Rambachan y Roth (2023): conjuntos de sensibilidad de suavidad y magnitud relativa con intervalos de longitud fija y valores de quiebre; véase `docs/es/honest_did.md`.
- **Proyecciones locales suavizadas** (`lp.smooth_lp`) — Barnichon y Brownlees (2019): LP penalizadas con B-splines y selección GCV/AIC/BIC/CV; véase `docs/es/smooth_lp.md`.
- **HANK no lineal en el espacio de secuencias** (`models.hank_sequence_space.solve_nonlinear_transition`) — transiciones de Broyden para choques MIT grandes sobre jacobianos genuinos de los hogares; véase `docs/es/hank_nonlinear.md`.
- **Gertler-Karadi (2011)** (`dsge.gertler_karadi`) — DSGE con fricciones bancarias bajo Klein y OccBin; véase `docs/es/gertler_karadi.md`.
- **BVAR con volatilidad estocástica** (`var.bvar_sv`) — muestreador de Gibbs KSC + FFBS, R̂ dividido, FRI condicionadas a la volatilidad, puntuaciones logarítmicas fuera de muestra y gráficos de abanico; véase `docs/es/bvar_sv.md`.

**Extensiones de macroeconomía moderna**

- **DiD escalonado** (`did.*`) — Callaway-Sant'Anna, Sun-Abraham y Borusyak-Jaravel-Spiess con errores estándar por bootstrap de panel; DiD sintético con errores estándar placebo, bootstrap o jackknife (Arkhangelsky et al. 2021, §5).
- **GMM de panel dinámico** (`dynpanel.*`) — Arellano-Bond, Blundell-Bond de dos etapas con corrección de Windmeijer + Hansen-J + AR(1)/AR(2) + colapso de Roodman.
- **Sorpresas monetarias de alta frecuencia** (`hfi.*`) — Gertler-Karadi 2015, Nakamura-Steinsson 2018, Jarociński-Karadi 2020.
- **Volatilidad** (`volatility.*`) — `SigmaObject` (traducción 1:1 de la clase MATLAB de MAV con API de descomposición extendida), BEKK, CCC, HAR-RV, basado en rango, diagnósticos ARCH-LM / Ljung-Box.
- **Nowcasting** (`nowcast.*`) — DFM-Kalman (Doz-Giannone-Reichlin) con manejo de bordes irregulares, MF-VAR de Mariano-Murasawa, combinaciones de pronósticos, reglas de puntuación probabilísticas.
- **Crecimiento en riesgo** (`gar.*`) — AR cuantílico, ajuste skew-t de ABG 2019, FCI al estilo NFCI.
- **Ciclos / cointegración / factores** — filtro de tendencia-ciclo de Hamilton 2018 (`cycles`), FM-OLS de Phillips-Hansen / DOLS de Stock-Watson / Phillips-Ouliaris (`cointegration_modern`), factores PCA + criterio IC de Bai-Ng (`factor`), MIDAS (`midas`), GMM de sistema CES de KORV (2000) (`korv_gmm`), control sintético + inferencia placebo (`synthetic_control`).
- **Espectral / wavelet** (`spectral`, `wavelet`) — PSD de Welch / espectro cruzado / coherencia (solo numpy.fft); descomposición de varianza wavelet MODWT-Haar.
- **Volatilidad realizada** (`realized_vol`) — varianza realizada, variación bipotencial, HAR-RV de Corsi.
- **Agentes heterogéneos / VFI / HANK en el espacio de secuencias** (`vfi.*`, `models.hank_sequence_space`) — iteración sobre la función de valor con EGM, ciclo de vida de horizonte finito, OLG, choques agregados de Krusell-Smith, entrada/salida de empresas de Hopenhayn, Epstein-Zin, tipos permanentes, trayectorias de transición y estimación por método de momentos. Además, HANK completo en el espacio de secuencias (Auclert et al. 2021) con el algoritmo Fake News en $\mathcal{O}(T^2)$ (`fake_news_algorithm`, `FakeNewsResult`) y simulaciones de transferencias fiscales focalizadas entre deciles de riqueza (`simulate_targeted_transfer`, `FiscalTransferResult`); backend de referencia en numpy con aceleración opcional mediante numba / mlx / cupy. Véanse los cuadernos en `notebooks/` para una galería de ejemplos.
- **Programación dinámica declarativa** (`dp`) — se declaran estados, choques, decisiones, la recompensa, las restricciones y una condición de vaciado de mercado como ecuaciones (sintaxis de expresiones de Dynare), y `Model.solve()` las compila a VFI, EGM con decisiones discretas y choques de preferencia, el esquema HJB en tiempo continuo o un bucle de Krusell-Smith; véase `docs/es/dp.md`.
- **Microdatos de encuestas y registro de fuentes** (`fetch.micro`, `fetch.registry`) — ACS PUMS y CPS del Census, la SCF de la Reserva Federal y la ENIGH del INEGI con sus diseños muestrales, de modo que medias, cuantiles, razones, coeficientes de Gini y participaciones del tope salen con errores estándar por pesos replicados o linealización de Taylor; una tabla de todas las fuentes con su clave, sus términos y si se pueden redistribuir; véase `docs/es/micro_data.md`.
- **Texto como datos** (`text`, `narrative`) — tokenizador multilingüe que conserva los números, matrices documento-término dispersas con TF-IDF y paneles por país y periodo, y un corpus narrativo almacenado y exportable; véase `docs/es/text_analysis.md`.

**Motores de programación dinámica continua y métodos de proyección**

- **Solvers de proyección continua** (`vfi.collocation`, `vfi.fem`) — Colocación con polinomios ortogonales de Chebyshev (nodos de extremos de Gauss y Lobatto) y proyección de elementos finitos de Galerkin con complementariedad de Fischer-Burmeister ($\Psi_{\text{FB}}^\epsilon(a, b) = 0$) para restricciones de endeudamiento ($k' \ge \bar{k}$); referencia analítica de crecimiento neoclásico de Brock-Mirman.
- **Splines que preservan forma y mallas dispersas** (`vfi.splines`, `vfi.smolyak`) — B-splines cúbicos de Cox-De Boor, splines cuadráticos de Schumaker (1983) que garantizan monotonicidad estricta y preservación de concavidad ($\partial g / \partial k \ge 0$), y colocación en mallas dispersas de Smolyak (1963) con escala $\mathcal{O}(N (\log N)^{d-1})$ para modelos multidimensionales ($d \in [2, 6]$).
- **EGM con elección discreta** (`vfi.dcegm`) — DC-EGM de Iskhakov, Jørgensen, Rust y Schjerning (2017) para modelos con elecciones discretas de jubilación/empleo y ahorro continuo, incorporando el algoritmo rápido de Upper Envelope para podar ramas subóptimas y choques de gusto con distribución de valor extremo.
- **Distribuciones estacionarias continuas y GE** (`vfi.continuous_distribution`) — Simulación de densidad continua no estocástica de Young (2010) preservando la conservación de masa a precisión de máquina ($\sum \mu^* = 1.0 \pm 10^{-15}$), iteración de potencias / solvers lineales dispersos, y búsqueda de raíces de equilibrio general continuo de Aiyagari para precios de factores ($K^s(r^*) = K^d(r^*)$).
- **Dinámica de transición continua bajo choques MIT** (`vfi.continuous_transition`) — Trayectorias de transición no lineal que acoplan EGM continuo hacia atrás con operadores de distribución de Young dependientes del tiempo hacia adelante ($\mu_{t+1} = T_t^* \mu_t$), resueltas mediante Quasi-Newton Broyden en el espacio de secuencias.
- **Gradientes paramétricos vía el TFI** (`vfi.analytic_gradients`) — Sensibilidades semianalíticas de parámetros mediante el teorema de la función implícita, con jacobianos de los residuos calculados por diferencias centrales. Admite soluciones de proyección continua de agente representativo y el equilibrio continuo canónico de Aiyagari mediante derivadas acopladas del hogar, la distribución estacionaria y el vaciado de mercados. Otros modelos de agentes heterogéneos requieren su propia implementación de derivadas.
- **Deep Macro y PINNs** (`vfi.deep_macro`) — Redes Neuronales Informadas por la Física (PINNs) en puro NumPy para modelos dinámicos de ultra alta dimensión (10+ estados continuos), activaciones acotadas que garantizan la factibilidad de recursos ($c > 0, k' > 0, c < W$), y muestreo de trayectorias ergódicas de Maliar et al. (2021).

**Economía espacial cuantitativa**

- **Equilibrio espacial de Allen-Arkolakis (2014)** (`spatial.allen_arkolakis`) — Equilibrio general geográfico continuo con costes de transporte bilateral tipo iceberg, movilidad laboral, aglomeración marshalliana ($\alpha$) y congestión de amenidades ($\beta$) (`AllenArkolakisModel`).
- **Estado de validación** — `docs/es/STRUCTURAL_VALIDATION_STATUS.md` indica, superficie por superficie, el cálculo soportado, el contrato de aceptación y los límites pendientes.

**Equilibrio general de comercio internacional (`puremacro.trade`, puremacro 5.2)**

- **Modelo de comercio multinacional y multisectorial** (`trade.calibrate_trade_model`, `trade.solve_trade_equilibrium`, `trade.TariffScenario`, `trade.run_scenario`) — Eslabonamientos insumo-producto, aranceles bilaterales sobre bienes intermedios y finales, y contabilidad consistente a precios de productor y de comprador: costes de los factores homogéneos, derechos valorados a precios del exportador y devueltos una sola vez, ahorro externo fijo y un numerario explícito. Cualquier número de países y sectores; las dimensiones, los países y los sectores salen de la tabla o de los argumentos. Véase `docs/es/trade_accounting.md`.
- **Bienestar y política arancelaria** (`trade.compute_hicksian_welfare`, `trade.solve_policy_equilibrium`, `trade.optimal_tariffs`, `trade.game`) — VE/VC por función de gasto con atribución exacta por extremos, recuperación auditada Newton → híbrido → continuación, aranceles óptimos y juegos arancelarios de Nash. Véanse `docs/es/trade_welfare.md` y `docs/es/trade_policy.md`.
- **Álgebra exacta de sombreros de Caliendo-Parro (2015)** (`trade.CaliendoParroModel`, `models.trade_policy.TradePolicySimulator`) — Aranceles contrafactuales sin estimar fundamentos no observados; `TradePolicySimulator.from_icio(2019)` se calibra con la tabla incluida.
- **Extensiones** — el CGE flexible (`trade.solve_flexible_trade_equilibrium`: CES anidada, Stone-Geary, Armington, márgenes de Atkeson-Burstein), el Newton por bloques exacto para CES anidada (`trade.ces_newton`), la demanda de los hogares y la incidencia distributiva (`trade.household`, `trade.distributional`), la continuación auditada (`trade.continuation`), un diagnóstico de estabilidad local (`trade.stability`), las tablas MRIO nativas (`trade.mrio`), el modelo arancelario de Leontief condensado (`trade.condensed`), un MRIO dinámico con previsión perfecta (`trade.dynamic`) y solvers opcionales en torch/MLX (`trade.gpu`).
- **Datos** — `trade.data.load_icio_data()` lee la tabla OCDE ICIO 2019 incluida (19 países del G20 más un resto del mundo, 20 secciones de la CIIU Rev. 4), que `tools/build_icio_isic.py` reconstruye a partir del archivo de la OCDE; `trade.data.synthetic_icio_table(nc, ns, seed=...)` genera una tabla sintética de cualquier tamaño. Véase «Datos incluidos y atribución» más abajo.

**Simulador de transmisión de política monetaria**

- **Simulador de transmisión monetaria y macroprudencial** (`models.monetary_transmission.MonetaryTransmissionSimulator`) — Motor comparativo HANK vs. RANK de transmisión de política con la descomposición de Kaplan-Moll-Violante (2018) entre canales directos e indirectos a través de 10 deciles de riqueza de una calibración estilizada (un gradiente pronunciado de PMC en HANK frente a la PMC plana de $1-\beta$ en RANK). Véase `docs/es/monetary_transmission.md`.

**ML causal, HJB en tiempo continuo, OccBin multirrestricción y tiempo real regional**

- **Aprendizaje automático doble / desesgado** (`causal.dml`) — Regresión parcialmente lineal de Chernozhukov et al. (2018) con puntajes ortogonales de Neyman-Robinson, validación cruzada por $K$ bloques y aprendices penalizados en NumPy puro (`LassoCoordinateDescent`, `RidgeGCV`); los puntos de entrada son `dml_plr` y `DoubleMLPLR`, y los aprendices son **únicamente lasso y ridge**. `DMLResult` incluye `.summary()`, `.plot()`, `.to_latex()`, `.to_typst()` y `.to_markdown()`.
- **HJB implícito en tiempo continuo y KFE adjunta** (`vfi.hjb_achdou`) — Esquema implícito de M-matriz *upwind* de Achdou, Han, Lasry, Lions y Moll (2022) resuelto con `scipy.sparse.linalg.spsolve`, con cambio de ingreso de Poisson de dos estados (intensidad $\lambda = 0.1$ por defecto, nuevo en 3.4) y la densidad estacionaria de $A^\top g = 0$. `solve_kfe_achdou` devuelve una **densidad** —masa nodal dividida entre el ancho de la celda— normalizada con pesos de cuadratura trapezoidal, de modo que integra a uno también en mallas no uniformes. `solve_aiyagari_continuous_hjb` cierra el modelo en equilibrio general, con `tol_ge` gobernando la convergencia y `converged` significando $|K^s - K^d| \le$ `tol_ge`.
- **OccBin multirrestricción** (`dsge.solve_multiconstraint_occbin`) — $M \ge 2$ restricciones de desigualdad ocasionalmente activas de forma simultánea (una cota inferior cero y un límite de colateral a la vez). Se publicó en 2.8.0; 3.4 la amplía y endurece: el empalme de regímenes arrastra **todas** las filas que difieren, `result.regimes[t]` es una máscara de bits (el bit $k$ se activa cuando la restricción $k$ está activa, así que `3` significa que ambas lo están), la no convergencia devuelve `converged=False` *con* un `UserWarning` que nombra cada motivo, y una restricción que no puede emparejarse uno a uno con su modelo genera `ValueError`.
- **Inferencia con instrumentos débiles de Montiel Olea-Pflueger** (`lp.iv`, `inference.weak_iv`) — El estadístico $F$ efectivo con valores críticos de la forma cerrada MOP $\mathrm{cv} = \chi^2_{K,\,1-\alpha}(K/\tau)/K$ (23.11 y 15.06 para $K = 1$ con $\tau$ = 10% y 20%), y un conjunto de Anderson-Rubin multiinstrumental invertido de forma exacta —intervalo acotado, dos semirrectas, toda la recta o vacío— en lugar de leerse de una malla. Los errores son robustos a heterocedasticidad y autocorrelación; **`lp_iv` no admite conglomerados y ningún conjunto de confianza es robusto a conglomerados** (`inference.weak_iv.olea_pflueger_f` acepta un argumento `cluster` sólo para el F efectivo). `la_lp_iv` se reexporta desde `puremacro.lp`.
- **Conectores en tiempo real de América Latina** (`fetch.realtime.{banxico,inegi,bcb,bcch}`) — Banco de México (SIE), INEGI (BIE), Banco Central do Brasil (SGS) y Banco Central de Chile (SIETE), con resolución separada de usuario y contraseña para el BCCh (`PASSWORD_ENV_VARS`, `get_password`), un canario de deriva de esquema configurable (`DRIFT_POLICIES`, `handle_drift`), `use_cache=False` que realmente omite la caché y cartuchos `.pmz` sin conexión. **Estas cuatro fuentes publican únicamente la edición vigente, así que su fecha de añada es la fecha de captura local y el historial de revisiones sólo se acumula con capturas repetidas en días distintos.** Las entradas del catálogo aún no confirmadas contra la API en vivo están marcadas con `VERIFY_ONLINE`.

**Econometría narrativa** (`narrative.*`)

Pipeline de variables instrumentales narrativas para política fiscal, mercado laboral e incertidumbre: esquemas canónicos `NarrativeEvent` / `NarrativeInstrument`, deduplicación, clasificadores por palabras clave y puntuación manual, construcción de panel, cargadores de replicación para conjuntos de datos canónicos (Romer-Romer, Mertens-Ravn). El clasificador basado en LLM (`narrative.scoring.llm`) y los módulos de fuentes HTTP (`narrative.sources.*`) operan fuera de Pyodide como canales laterales.
Las fuentes disponibles incluyen:
- **Libro Beige** — corpus del Beige Book de la Fed a partir de las páginas modernas de federalreserve.gov y las páginas históricas del FOMC, con análisis por sección canónica y por distrito (`puremacro.narrative.sources.iter_beige_book`, `puremacro.narrative.indices.bbui`).
- **Narrativa ejecutiva estadounidense** — Economic Report of the President (`iter_erp`), State of the Union (`iter_sotu`) e informes del CBO (`iter_cbo`); tres índices asociados `erpui`, `sotuui`, `cboui`. Las solicitudes de cuerpo al CBO recurren de forma transparente a la Wayback Machine cuando cbo.gov devuelve un desafío DataDome.
- **Narrativa legislativa de la UE** — actos vinculantes de EUR-Lex (`iter_eurlex`) y debates plenarios verbatim del Parlamento Europeo (`iter_ep_debates`); dos índices trilingües EN/DE/FR `eurlex_ui` y `ep_ui`. Enumeración de EUR-Lex mediante el endpoint público SPARQL de Cellar (obtención por acto enrutada por Wayback debido a la protección AWS-WAF del sitio en vivo); PE mediante CDX de Wayback con cobertura desde la Legislatura 7 (2009-07-14).
- **Archivo de Bluesky** — gobernadores de bancos centrales y ministros de finanzas mediante AT Protocol (`iter_bluesky_posts`, `bluesky_ui`). Lista semilla de 29 identificadores seleccionados manualmente (`BLUESKY_KNOWN_HANDLES`); 12 resueltos al 2026-05-25. Soporte multilingüe mediante el argumento `languages=...` del conector; el índice utiliza por defecto agregación mensual a nivel de actor (`aggregate_to="actor_month"`) para mitigar la degradación del LUI con textos cortos.
- **Desacuerdo entre fuentes** — `consensus_disagreement` calcula la media y desviación estándar transversal sobre cualquier subconjunto de índices narrativos; `CROSS_SOURCE_GROUPS` documenta los subconjuntos temáticos.

Los conectores bloqueados por WAF / protección anti-bot (EUR-Lex, Parlamento Europeo, CBO) recurren a la Wayback Machine mediante el helper compartido `puremacro.narrative.sources._wayback`. La cobertura está limitada por lo que Wayback haya archivado.

**Modelos de lenguaje locales** (`puremacro.llm`). Las funciones con LLM anteriores (`score_llm`, `llm_prob_kernel`) se ejecutan sobre un modelo pequeño en el propio dispositivo, sin clave de API: `puremacro.llm.complete(prompt)` elige MLX (Mac, y el iPad con la app Juno), llama.cpp, Ollama o un servidor compatible con OpenAI, y ajusta el modelo (Qwen3 1.7B, 4B u 8B, Apache-2.0) a la memoria del dispositivo. Cada respuesta se guarda en una caché de completados indexada por modelo y prompt, no por motor, así que una caché construida una vez en una Mac responde las mismas llamadas en un iPad, en Windows, en Colab o en el navegador, donde el modo `cache` la lee sin ningún modelo instalado. Véase `docs/es/local_llm.md`.

**Pipelines de datos** (incorporados recientemente; véase `ARCHITECTURE.md`)

- **Captadores** (`fetch.*`) — FRED / ALFRED, SDMX-CSV (OCDE, Eurostat, BCE, SDMX-Central del FMI), EPU / GPR / WUI / JLN / Fernald, OCDE-MEI / QNA / Energía / Tipos de cambio, ILOSTAT, Yahoo, hoja rosa del Banco Mundial, además de cargadores FRED por estado para el seguimiento subnacional de EE. UU.
- **Cuentas nacionales largas** (`fetch.qna_long_panel`) — la serie de la OCDE
  extendida hacia atrás, país por país, empalmando por ratios las añadas
  nacionales archivadas: **España hasta 1970T1** (+100 trimestres) y **Japón
  hasta 1955T2** (+155), con la procedencia de cada serie y trimestre. El
  empalme conserva las tasas de crecimiento de la añada antigua e informa de
  cuán estable es el ratio de cada juntura: si el ratio deriva a lo largo del
  solape, las dos añadas discrepan sobre el crecimiento y el nivel empalmado
  depende del trimestre de anclaje. Otras siete fuentes candidatas no aportan
  ni un trimestre, y el motivo queda registrado en `LONG_PANEL_KNOWN_GAPS`.
  Véase `docs/long_panel.md`.
- **Datos en tiempo real** (`fetch.vintage_panel`, `fetch.realtime.*`) — las *ediciones* publicadas de una serie, con diez proveedores tras una sola llamada: el archivo de revisiones OCDE-STES (42 economías, ediciones mensuales desde 1999), ALFRED, la base Gerda del Bundesbank, el libro de tiempo real del ONS (746 ediciones desde 1961), las tablas de vintages de Statistics Canada, la base del BCE/EABCN y los cuatro conectores latinoamericanos añadidos en 3.4 (Banco de México, INEGI, Banco Central do Brasil, Banco Central de Chile). Incluye el instrumental de revisiones: triángulos de revisión, primera y última estimación, `r_t = y_f - y_p`, y el contraste de noticia frente a ruido de Mankiw-Shapiro (`vintages.mankiw_shapiro`). Cada proveedor documenta qué significa exactamente su fecha de edición, porque no coinciden entre sí: los primeros seis llevan una fecha genuina de publicación o de edición, mientras que **las cuatro fuentes latinoamericanas publican únicamente la edición vigente, así que su fecha de añada es la fecha de captura local** y el historial de revisiones sólo se acumula con capturas repetidas en días distintos. Véase `docs/es/real_time_data.md`.
- **Constructores modulares de panel** (`build_panel`, `build_subnational_panel`, `build_climate_panel`, `build_financial_panel`) — puntos de entrada únicos que materializan paneles trimestrales y mensuales de países, estados de EE. UU., clima/energía y macrofinancieros a partir de los captadores, con agregaciones automáticas de frecuencia (M→Q, A→Q), etiquetado de regímenes, ajuste estacional (X-13 / STL como alternativa) y seguimiento de datos faltantes.
- **Ecosistema de datos macro globales** (`fetch.emissions`, `fetch.energy_transition`, `fetch.commodities`, `fetch.financial`) — captadores sin clave y en caché para emisiones de gases de efecto invernadero del Banco Mundial WDI y OCDE SDMX por sector; generación eléctrica por fuente y cuotas de transición limpia; conjuntos ampliados de precios de referencia de materias primas del Banco Mundial Pink Sheet y FMI (energía, metales, agricultura, fertilizantes); e indicadores de estabilidad financiera internacional (rendimientos soberanos, tasas de política monetaria, brechas crédito/PIB del BIS, precios de vivienda y condiciones financieras). Véase `docs/es/data_ecosystem.md`.
- **Instrumentos** (`instruments.*`) — registro de instrumentos, composición y cargadores externos (ruta de clave API de FRED); columna vertebral de la maquinaria LP-IV.
- **Bartik / shift-share** (`bartik.*`) — participaciones, sensibilidades, pesos de Rotemberg, exposición EPU a nivel de condado.
- **Econometría espacial** (`spatial.*`) — matrices de pesos espaciales (contigüidad, k-NN, decaimiento por distancia, flujos económicos), I de Moran / C de Geary, HAC espacial de Conley y el HAC espacio-temporal de Hsiang detrás de `panel_lp(cov_type="conley")`, los modelos de corte transversal (`sar`, `sem`, `sdm`, `slx`) con la batería de especificación `lm_spatial_tests` y los impactos directo / indirecto / total de LeSage-Pace (`spatial_effects`), paneles espaciales (`spatial_panel`) y proyecciones locales espaciales (`spatial_lp`); además del DiD robusto a desbordamientos por anillos de distancia (`did.spatial_did`) y el VAR Global de Pesaran (`var.gvar`). Véanse `docs/es/spatial.md` y `docs/es/gvar.md`.
- **Utilidades de datos misceláneas** — cargador EU-KLEMS 2023 (`klems`), agregador NEER del BIS (`bis_neer`), empalme homogéneo de vintage G9 (`long_panel`), participación laboral de Gollin (`labor_share`), series en tiempo real por vintage (`vintages`), ajuste estacional (`sa`).
- **Flujos laborales** — transiciones E/U/N de tres estados a partir de los agregados CPS del BLS (`labor_flows`) y transiciones F/I/U/N de cuatro estados a partir de los microdatos ENOE para México (`labor_flows_enoe`).

**Trabajar fuera de una estación de trabajo** (`runtime.*`, `runtime.colab`, `pocket.*`, `longrun.*`)

La promesa central del paquete es que el núcleo de estimadores corre en un iPad. Estos módulos hacen que esa promesa sea utilizable, y no sólo cierta: `runtime` informa de lo que la máquina puede hacer realmente (¿sockets? ¿parquet? ¿hilos?) y encamina el HTTP por el navegador cuando no hay sockets; `runtime.colab` proporciona descarga transparente de tareas pesadas a Google Colab con sincronización y persistencia en `.pmz`; `pocket` empaqueta datos en cartuchos `.pmz` portátiles y autoverificables, de modo que un panel construido en línea se abre sin conexión; `longrun` ejecuta bootstraps y cadenas en trozos reanudables que sobreviven a la suspensión de la aplicación por parte del sistema, con resultados invariantes al modo en que se troceó el trabajo. Véase «juno.sh / iPad» más abajo.

**Cuaderno de bocetos DSGE, paridad con Dynare y motores de frontera** (`dsge.build`, `dsge.dynare`, `dsge.cli`, `dsge.occbin`, `dsge.bayesian`, `dsge.perfect_foresight`)

Escriba las condiciones de equilibrio como una función de Python o cargue archivos `.mod` estándar de Dynare (`load_mod`, `parse_mod`). Resuelve aproximaciones de 1er y 2do orden con diferenciación de paso complejo, poda (*pruning*) de Kim, Kim, Schaumburg y Sims (2008), derivadas cruzadas ($g_{xu}, g_{uu}$), correcciones por riesgo ($g_{\sigma\sigma}$), reglas de decisión de Dynare `oo_.dr` y momentos teóricos analíticos (`stoch_simul`). Incluye la herramienta de línea de comandos `puremacro-dynare`, el algoritmo lineal por tramos OccBin de Guerrieri e Iacoviello (2015) para cotas de tasa cero (ZLB), relajación no lineal de Newton-Raphson de Boucekkine-Juillard para previsión perfecta y estimación bayesiana completa por MCMC (Laplace + Metropolis-Hastings adaptativo). Sin matrices derivadas a mano ni compiladores Fortran/C++, y con un núcleo numérico importable bajo Pyodide. La ejecución en el navegador tiene soporte limitado; consulte la [guía de ejecución](docs/es/tablet.md) para los límites de formatos de archivo, red y cómputo.

**Artefactos docentes**

`teaching.*` es un canal lateral de investigación y docencia que envuelve intencionadamente `statsmodels` / `linearmodels` / `arch` para que los cuadernos puedan comparar los estimadores puros en numpy de puremacro con los paquetes canónicos. **No está cubierto por la promesa de compatibilidad con Pyodide.**

## Instalación

### Desde PyPI (usuarios)

Utilice un entorno virtual nuevo para que la resolución de `pandas`, `numpy` y `scipy` no entre en conflicto con paquetes de una instalación compartida de Python (como `numba` o widgets de Jupyter que acotan `numpy` o `pandas`):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install puremacro
```

Esto instala las **cinco dependencias base** (numpy, scipy, pandas, matplotlib, requests): todo lo que necesitan los estimadores y la capa `fetch` para importarse. Todas se distribuyen con Pyodide, así que `%pip install puremacro` funciona en el navegador. Leer archivos parquet o Excel requiere los motores opcionales de formato de archivo:

```bash
pip install "puremacro[io]"      # añade pyarrow (parquet) y openpyxl (.xlsx)
```

Las lecciones ENOE del curso (08, 24), `build_all`, el atlas de choques y las cachés de `fetch.labor*` necesitan `[io]`; el código que necesita un motor ausente falla de inmediato e indica el extra. Los demás extras cubren las funciones opcionales que se listan más abajo.

### Local (desarrollo)

Desde el directorio del paquete `puremacro/` (el que contiene este `README.md` y `pyproject.toml`):

```bash
pip install -e .
```

Para ejecutar las pruebas de paridad del entorno de desarrollo, instale también las dependencias opcionales:

```bash
pip install -e '.[dev]'
```

Para utilizar el extractor de cuerpo PDF de `narrative.sources`:

```bash
pip install -e '.[narrative]'
```

Otros extras opcionales: `[backend]` (numba + Apple-Silicon mlx), `[cuda]` (NVIDIA cupy), `[io]` (pyarrow + openpyxl: parquet y `.xlsx`), `[data]` (captadores yfinance / fredapi / xlrd, más los motores de `[io]`), `[llm]` (puntuación narrativa respaldada por Anthropic), `[embeddings]` (puntuación narrativa con sentence-transformers), `[notebooks]` (construcción de cuadernos con jupytext).

Para los conectores que requieren caché en disco bajo demanda y regulación por host, las variantes `safe_get_bytes_cached` y `safe_get_text_cached` aplican una caché indexada por SHA-256 en `~/.cache/puremacro/http/`. Defina `PUREMACRO_HTTP_NO_CACHE=1` para omitirla.

### juno.sh / iPad (no soportado; en la medida de lo posible)

Suba el directorio `puremacro/` a su espacio de trabajo en juno.sh y luego, en una celda de cuaderno:

```python
# requires: un kernel de Jupyter (magia de IPython)
%pip install ./puremacro
```

Todas las dependencias base se distribuyen con Pyodide, así que ese comando resuelve sus dependencias desde la propia distribución de Pyodide, sin llegar a PyPI; lo mismo vale para `%pip install puremacro` y para `await micropip.install("puremacro")`. Las rutas en parquet (`cache`, `fetch.labor*`, `shock_atlas`, `build_panel`) necesitan además `pyarrow`: las distribuciones recientes de Pyodide (314.x, la del playground) lo incluyen, así que ahí funciona `%pip install pyarrow`, y las antiguas (0.28) no. Los lectores de `.xlsx` necesitan `openpyxl`, que es Python puro pero sólo se instala donde el núcleo puede llegar a PyPI. El navegador **no** es un destino de despliegue soportado: el material docente presupone una instalación local.

#### Averiguar qué puede hacer realmente la tableta

`puremacro.runtime` lo responde en tiempo de ejecución, en lugar de dejar que se descubra un *traceback* cada vez:

```python
from puremacro import runtime
print(runtime.report())
#  host       : pyodide 3.12.7 (wasm32)
#  device     : tablet
#  network    : js-fetch (call runtime.enable_browser_network())
#  parquet    : unavailable -> use puremacro.runtime.store / pocket
#  threads    : no (1 cpu, unknown)
#  backends   : numpy
```

La detección es heurística — ninguna API dice «esto es Juno» —, así que cada campo puede fijarse con `PUREMACRO_HOST`, `PUREMACRO_DEVICE`, `PUREMACRO_SOCKETS`, `PUREMACRO_PARQUET` o `PUREMACRO_THREADS`. Esta última decide si los motores de remuestreo construyen un grupo de hilos: con `PUREMACRO_THREADS=0` todos ejecutan el bucle simple, que es lo que necesita un núcleo de navegador. Cuando no hay hilos disponibles, `n_jobs` se ignora en vez de lanzar un error.

#### Las tres cosas que fallan, y qué hacer al respecto

**Sin sockets.** Bajo Pyodide ni `requests` ni `urllib` pueden abrir una conexión, de modo que toda llamada a `fetch.*` falla aunque el núcleo de estimadores se importe sin problema. Una sola llamada encamina toda la capa de descarga existente por la red del propio navegador:

```python
# requires: Pyodide
from puremacro import runtime
from puremacro.fetch import fetch_xrate_monthly

runtime.enable_browser_network()
fx = fetch_xrate_monthly(["MEX"])
```

Los puntos de acceso deben enviar `Access-Control-Allow-Origin` — algunas API estadísticas públicas lo hacen; muchos sitios gubernamentales tras un WAF, no. Una petición bloqueada lo indica y nombra a CORS; `proxy=` permite encaminar por un proxy CORS propio.

**Sin pyarrow.** Empaquete los datos donde estén la red y pyarrow, y ábralos donde no estén. Un cartucho es un único archivo autoverificable que lleva consigo su propia procedencia:

```python
import numpy as np
import pandas as pd
from puremacro import pocket

# Un DataFrame para transportar (en la práctica: el panel recién descargado)
panel = pd.DataFrame(
    {"USA": [1.0, 1.2, 1.1], "DEU": [0.8, 0.9, 1.0]},
    index=pd.period_range("2025Q1", periods=3, freq="Q"),
)

# estación de trabajo
pocket.pack(panel, "g7.pmz", source="OECD QNA", vintage="2026-08-19")

# iPad, modo avión
cart = pocket.load("g7.pmz")
panel = cart.frame()          # verificado por SHA-256 al leer
cart.provenance.vintage       # '2026-08-19'
print(cart.summary())
```

Llevar un *archivo* a un iPad suele costar más que el propio análisis, así que un cartucho también viaja como texto: `pocket.to_base64("g7.pmz")` en una máquina y `pocket.from_base64(blob, "g7.pmz")` en la otra.

**La aplicación se suspende.** iPadOS detiene una aplicación en segundo plano, y un bootstrap de cuatro minutos no sobrevive a que alguien conteste un mensaje. `puremacro.longrun` calcula por trozos, guarda tras cada uno y se reanuda en una sesión posterior:

```python
import numpy as np
from puremacro import longrun

rng = np.random.default_rng(0)
Y = rng.standard_normal((120, 2))          # sus datos del VAR

def one_draw(i):
    """Una replicación bootstrap: devuelve aquello de lo que quiere las bandas."""
    idx = np.random.default_rng(i).integers(0, len(Y), len(Y))
    return Y[idx].mean(axis=0)

job = longrun.bootstrap(one_draw, 2000, checkpoint="irf.ckpt")
job.run(seconds=30)     # 240/2000 · 12% · ~220 s de cómputo restantes
job.run(seconds=30)     # ... y otra vez tras la suspensión de la aplicación
bands = np.percentile(job.result(), [5, 95], axis=0)
```

La extracción *i* siempre usa `default_rng([seed, i])`, así que un trabajo reanudado a lo largo de cinco sesiones da resultados idénticos bit a bit a uno que corrió de un tirón — que es lo que hace publicable una ejecución reanudada.

**Ajustar el trabajo a la máquina.** `runtime.fit(n_boot=2000)` devuelve lo que esta máquina debería intentar de verdad, y `runtime.budgeted(estimator)` acota los argumentos de coste de una llamada. Ambos son opcionales: ningún valor por defecto de ningún estimador ha cambiado, de modo que un script que corre en su portátil produce los mismos números de siempre. Sólo se acotan los parámetros de coste — `horizon` cambia *qué* se estima, así que se deja intacto.

### Ejecutar las funciones LLM de forma gratuita (modelos locales)

Las funciones LLM narrativas (`score_llm`, `llm_prob_kernel`) se ejecutan sobre un **modelo local** — sin clave de API, sin API de pago, $0. Todo lo demás en puremacro ya es gratuito; esto cierra el único componente que antes requería pago.

Instale un motor una sola vez (cualquiera de los siguientes):

```bash
pip install "puremacro[local-llm]"     # llama.cpp (cualquier SO) + mlx-lm en todo Mac; MLX solo funciona en Apple silicon
# o instale Ollama (https://ollama.com) — sin dependencias Python — y luego:  ollama pull qwen3:4b
```

Luego utilice un backend local (mismas firmas que los backends de pago):

```python
# requires: un motor LLM local (llama-cpp-python o mlx-lm) y un corpus `records`
from puremacro.narrative.scoring import score_llm, LocalBackend
events = score_llm(records, backend=LocalBackend("default", engine="auto"))

from puremacro.narrative.indices import llm_prob_kernel, LocalProvider
idx = llm_prob_kernel(records, provider=LocalProvider("default"),
                      category="economic uncertainty")
```

`engine="auto"` selecciona el mejor motor instalado (GPU de Apple via MLX → llama.cpp → un servidor Ollama en ejecución → un servidor compatible con OpenAI en el puerto 8080 o 1234; para cualquier otro servidor pase `base_url=`). Modelos: `"default"` es el modelo de referencia `qwen3-4b`; `"small"` (`qwen3-1.7b`) y `"large"` (`qwen3-8b`) son los otros peldaños, y los nombres de 4.8.1 (`qwen2.5-3b-instruct`, `gemma2-2b`, `llama3.2-3b`, `phi3.5`) o cualquier identificador de modelo del motor siguen funcionando. Las respuestas se guardan en caché por modelo y prompt, así que `PUREMACRO_LLM_MODE=cache` puntúa sin ningún motor instalado un corpus que se puntuó una vez en cualquier máquina. Véanse `docs/es/local_llm.md`, `puremacro/examples/narrative_local_llm.py` y el cuaderno `local_llm_uncertainty`. (La inferencia local corre en equipos de escritorio. En el iPad con Juno se selecciona MLX, donde `mlx` y `mlx-lm` importan; una completación ahí aún no está verificada en un dispositivo. En el playground del navegador solo responde la caché.)

## Compatibilidad con Pyodide

La promesa de compatibilidad en tiempo de ejecución es: únicamente `numpy + scipy + pandas + matplotlib` serán importados por el código de los *estimadores* que se distribuye en la rueda. `statsmodels`, `linearmodels`, `arch` y `pypdf` son todos exclusivos del entorno de desarrollo, están limitados a extras o se importan de forma diferida tras una verificación.

Otro paquete, `requests`, está declarado como dependencia base en `pyproject.toml` (**cinco en total**), porque la capa `fetch` y las fuentes narrativas lo importan a nivel de módulo, aunque nunca toque la ruta de los estimadores. Es Python puro y, como los otros cuatro, se distribuye con Pyodide. Toda dependencia base debe hacerlo: el playground de JupyterLite instala con el respaldo de PyPI desactivado, y `tests/test_pyodide_compat.py` lo exige.

Los motores de formato de archivo forman el extra opcional `[io]` (incluido también en `[data]` y `[dev]`):

- `pyarrow` — el motor parquet que necesita `pandas.read_parquet` (`cache`, `fetch.labor*`, `shock_atlas`, `build_panel` y los datos ENOE en parquet de las lecciones 08 y 24 del curso). Sin él, `cache` recurre al almacén `.pmz`, que no necesita pyarrow.
- `openpyxl` — el motor `.xlsx` que necesita `pandas.read_excel`. Dieciocho módulos distribuidos leen Excel: entre ellos los descargadores de EPU, WUI, JLN, LMN, Fernald, GPR y del Pink Sheet del Banco Mundial.

Ambos fueron dependencias base hasta 3.3.0. Salieron porque ninguno se distribuye con todas las versiones de Pyodide, así que cualquiera de los dos rompía la instalación del playground. El riesgo que convirtió a openpyxl en dependencia base (que `build_all` convirtiera cada fallo en un `print` y devolviera un panel sin la mayor parte de sus indicadores de incertidumbre y sin decirlo) se resuelve ahora en su origen: `build_all`, el atlas de choques y el panel climático comprueban los motores antes de hacer nada y fallan indicando el comando de instalación.

Véase `ARCHITECTURE.md` → «contrato de compatibilidad con Pyodide» para la justificación completa.

La prueba de regresión correspondiente es `tests/test_pyodide_compat.py` — recorre cada submódulo distribuible y verifica que ningún módulo prohibido figure en `sys.modules`. Si agrega una nueva dependencia opcional, siga el patrón de importación diferida existente (véanse `narrative.scoring.llm` o `fetch._seasonal._x13_arima_analysis` como ejemplos canónicos).

## Inicio rápido

**Primeros 5 minutos — sin conexión, sin archivos de datos, sin clave de API.** La verificación más rápida de que la instalación funciona (un SVAR con restricciones de signo sobre un proceso generador de datos sintético de 3 variables; sin red, sin datos, semilla fija):

```bash
python -m puremacro.examples.sign_restrictions_uhlig
```

O bien, en Python, sobre un sistema sintético construido en tres líneas:

```python
import numpy as np
import pandas as pd
import puremacro as pm

# Un pequeño sistema sintético de 3 variables (sin archivos de datos, sin clave de API).
rng = np.random.default_rng(0)
T = 200
Y = rng.standard_normal((T, 3)).cumsum(0)          # ndarray, shape (T, 3)

# SVAR identificado por Cholesky con bandas de confianza al 90% mediante bootstrap de residuos.
from puremacro.var.identify import cholesky_svar
res = cholesky_svar(Y, p=2, horizon=20, n_boot=500, ci=0.90)
print(res.summary())
res.plot(target_idx=0, shock_idx=0)        # Gráfico de FRI en 1 línea con bandas
print(res.to_latex(target_idx=0, shock_idx=0))  # Tabla lista para LaTeX

# LP-HAC para un solo país: respuesta de y a un choque sintético.
panel = pd.DataFrame({"y": Y[:, 0], "shock": rng.standard_normal(T)})
from puremacro.lp import lp_hac
irf = lp_hac(panel, y="y", x="shock", horizon=20, lags=2, ci=0.90)
print(irf.summary())
irf.plot(title="Respuesta de y al choque estructural")
print(irf.to_latex())                      # Tabla lista para LaTeX
```

Las claves de API opcionales se resuelven de forma centralizada (no se necesita ninguna para los ejemplos sintéticos anteriores):

```python
from puremacro import credentials
credentials.status()                  # see what's configured (no values leaked)
# credentials.require("fred")         # raises with a signup URL if the key is missing
```

## Piedra de Rosetta — Guía de equivalencias para macroeconomistas

Si proviene de Stata, MATLAB/Dynare o statsmodels:

| Tarea / Estimador | Stata | MATLAB / Dynare | statsmodels / linearmodels | **`puremacro`** |
|---|---|---|---|---|
| **SVAR de Cholesky** | `var y1 y2, lags(1/4)` + `irf create` | `varm` / VAR Toolbox | `VAR(Y).fit(4).irf(20)` | `var.identify.cholesky_svar(Y, p=4, horizon=20)` |
| **SVAR de Blanchard–Quah** | `svar y1 y2, lreq(...)` | VAR Toolbox `bq_svar` | `SVAR(..., svar_type='B')` | `var.identify.bq_svar(Y, p=4, horizon=20)` |
| **Restricciones de signo** | Plugin de usuario | Rubio-Ramírez / VAR Toolbox | — | `var.identify.sign_restrictions(Y, restrictions={0: [+1, -1]}, p=4)` |
| **SVAR con Proxy / IV externo** | `svariv` | Mertens & Ravn SVAR-IV | — | `var.identify.proxy_svar(Y, p=4, instrument_series=z)` |
| **Proyecciones locales (HAC)** | `jorda` / MCO manual | Código de Jordà (2005) | `OLS(y_h, X).fit(cov_type='HAC')` | `lp.lp_hac(df, y="y", x="shock", horizon=20, lags=4)` |
| **LP-IV dependiente de estado** | 2SLS con interacción manual | — | — | `lp.lp_state_dep_iv(df, y="y", x="g", z="news", state="u")` |
| **PL de panel (Driscoll–Kraay)** | `xtscc` | Panel LP toolbox | `PanelOLS(..., cov_type='driscoll-kraay')` | `lp.panel_lp_dk(df, y="y", x="z", unit_col="id", time_col="t")` |
| **GMM de panel dinámico** | `xtabond y x, lags(p) twostep vce(robust) noconstant` | Arellano–Bond MATLAB | — | `dynpanel.ab_gmm(y, panel_id, time_id, lag_dep_var=p, X_exog=X, collapse=False)` |
| **DiD escalonado** | `csdid y, ivar(id) time(t) gvar(g)` | — | — | `did.callaway_santanna(df, unit="id", time="t", outcome="y", treat_time="g")` |
| **DiD sintético** | `sdid y id t d, vce(placebo)` | synthdid paquete R | — | `did.synthetic_did(df, unit="id", time="t", outcome="y", treat_time="g", se_method="placebo")` |
| **VAR aumentado con factores (FAVAR)** | — | BBE (2005) MATLAB | — | `var.favar(panel_df, policy_series, n_factors=3, horizon=20)` |
| **Iteración de función de valor** | — | VFIToolkit `ValueFnIter_Case1` | — | `vfi.VFIProblem(a_grid, z_grid, P_z, return_fn, beta).solve()` |
| **DSGE lineal (QZ / BK)** | — | Dynare `stoch_simul` / Klein `solab` | — | `dsge.klein.klein_solve(A, B, n_pre=..., C=C)` |
| **DSGE a partir de ecuaciones / .mod** | — | Dynare `.mod` file | — | `dsge.load_mod("rbc.mod")` / `dsge.build_dynare(eqs)` |
| **DSGE con poda de 2do orden** | — | Dynare `stoch_simul(order=2, pruning)` | — | `dsge.build_dynare(eqs, order=2)` / `m.solve_second_order()` |
| **Línea de comandos `puremacro-dynare`** | — | `dynare model.mod` en terminal | — | `puremacro-dynare model.mod --order 2 --fevd --plot` |
| **OccBin (ZLB / lineal por tramos)** | — | Dynare `occbin_solver` / Guerrieri & Iacoviello | — | `dsge.solve_occbin(m_normal, m_zlb, constraint, shocks)` |
| **Previsión perfecta no lineal** | — | Dynare `simul` (Boucekkine-Juillard) | — | `dsge.solve_perfect_foresight(m, shocks=shocks, periods=100)` |
| **DSGE Bayesiano (MCMC)** | — | Dynare `estimation(...)` (Metropolis-Hastings) | — | `dsge.estimate_dsge_bayesian(loglik, priors, n_draws=10000)` |
| **Fake News en espacio de secuencias** | — | SSJ (Auclert et al. 2021) Python/Julia | — | `models.fake_news_algorithm(T=40)` / `models.simulate_targeted_transfer(...)` |
| **Raíz unitaria GLS (DF-GLS)** | `dfgls y, maxlag(4)` | Código ERS (1996) | `adfuller` | `stat_tests.unit_root.dfgls_test(y, regression="ct")` |
| **Ajuste estacional** | `x13 y` | Wrapper X-13 | `STL` / `x13` | `sa.x11_arima(y, period=12)` / `sa.deseasonalize_x13(df, "y", by="id")` |
| **Colocación Continua / FEM** | — | VFIToolkit / Miranda-Fackler | — | `vfi.CollocationProblem(domain, orders=7)` / `vfi.FEMProblem(...)` |
| **Deep Macro PINNs (10+ estados)** | — | — | — | `vfi.DeepMacroModel.multi_country_growth(...)` / `vfi.solve_deep_macro(...)` |
| **GE Gravitacional Espacial** | — | Replicación Allen-Arkolakis | — | `spatial.AllenArkolakisModel.from_coordinates(...)` |

Las replicaciones de extremo a extremo de artículos canónicos y cuadernos pedagógicos se encuentran en `notebooks/` y `puremacro/examples/`:
- **Estudios reproducibles, flujos DSGE no lineales y macroeconomía de frontera**: flujos de trabajo de VAR monetario con datos congelados, transferencias a hogares y aranceles en redes de producción, con archivos portátiles del estudio y diagnósticos conservados (`69`), comandos `.mod` ordenados, condicionamiento de Sylvester, políticas separables de Chebyshev y transiciones restringidas Newton–Krylov (`70`), y la suite completa de frontera que une AD hacia adelante, HANK en espacio de secuencias, OccBin podado de orden superior, nowcasting de frecuencia mixta, HJB en tiempo continuo, equilibrio general de redes/espacial y mallas contrafactuales con autoauditoría en `PolicyStudio` (`71`).
- **Suite insignia de frontera v6.0.0**: Protocolo unificado de modelo diferenciable con métodos de gradiente nativos documentados, motor SMC templado vectorizado, demostraciones reducidas HANK no lineales y de riesgo agregado, default soberano cuantitativo con paradas súbitas y colateral, proyecciones locales distributivas con aditividad exacta e IAM espacial climático dinámico integrado (`72`).
- **Cuadernos tutoriales pedagógicos v6.0.0**: Default soberano cuantitativo, vencimiento de deuda de largo plazo, paradas súbitas con restricciones de colateral y contrafactuales de reestructuración de deuda (`73`); proyecciones locales distributivas funcionales y cuantílicas con aditividad transversal exacta, comprobaciones de identidad del puente, SMC templado adaptativo y transiciones no lineales en espacio de secuencias (`74`); cuellos de botella en cadenas de suministro con CES de 2.º orden de Baqaee–Farhi, álgebra dinámica de sombreros de migración espacial, IAM climático integrado multirregional y reportes interactivos autoauditados con PolicyStudio (`75`); y política óptima de Ramsey en espacio de secuencias, iteración temporal precautoria en la ZLB, contrafactuales SVAR y carteras macroeconómicas por regímenes (`76`).
- **Replicaciones de resultados publicados**: discreción óptima, regla simple y compromiso atemporal de Clarida, Galí y Gertler (1999) verificados fórmula por fórmula, con la advertencia sobre pérdidas incondicionales y condicionales (`66`), las tablas de Huggett (1993) y Aiyagari (1994) resueltas de nuevo, con cotas de error numérico, un solucionador independiente y el efecto de la cadena de Markov (`67`), y la perturbación de tercer orden verificada tensor por tensor con formas cerradas y Dynare 7.0 en vivo (`68`).
- **Nowcasting regional, ML causal y política comercial**: nowcasting sintético de América Latina con atribución de noticias por añadas (`59`), Double ML interactivo IRM y DML-IV (`60`), simuladores de política comercial y HANK (`61`), bloques del CGE comercial flexible (`62`), juegos arancelarios hicksianos con recuperación auditada del equilibrio (`63`), cotas espectrales y continuación de Keller (`64`), y cascadas de costes en cadenas globales de valor con atribución de la VE/VC hicksiana (`65`).
- **ML causal, HJB en tiempo continuo y tiempo real regional**: HJB implícito con KFE adjunta y EG de Aiyagari (`56`), OccBin multirrestricción acoplado con DML (`57`) y añadas macroeconómicas en tiempo real de América Latina (`58`).
- **DP continuo y Deep Macro**: Chebyshev vs FEM Galerkin (`51`), dinámica de transición continua bajo choques MIT (`52`), sensibilidades paramétricas IFT y estimación GMM (`53`) y PINNs de Deep Macro con 10 estados (`54`).
- **Escaparates de política aplicada**: Postura de política monetaria de bancos centrales y abanicos de proyección (`47`), nowcasting DFM en tiempo real y descomposición de noticias (`48`), GaR macroprudencial y conectividad sistémica (`49`), y multiplicadores fiscales trimétodo con DSA soberano (`50`).
- **Frontera DSGE y HANK**: Recursión exacta del gradiente analítico de Kalman (`43`), puente espacio-secuencial HANK desde `.mod` (`44`), política discrecional óptima vs compromiso y shocks de noticias (`45`), y filtrado de partículas con MS-DSGE (`46`).
- **Replicaciones canónicas**: Smets-Wouters 2007 (`41`, `42`), Bloom 2009 (`bloom2009.py`), SVAR narrativo de Mertens-Ravn (`svariv_mertens_ravn.py`), narrativa monetaria de Romer-Romer (`romer_romer_*.py`) y aproximadamente 75 más.
Todos los cuadernos cumplen estrictamente el contrato con Pyodide y la arquitectura pedagógica de 7 secciones de `notebooks/_TEMPLATE.md`.

## Documentación

- **`docs/es/quickstart.md`** — Guía de inicio rápido en 2 minutos cubriendo estimadores principales y exportación para publicaciones.
- **`docs/es/autodiff_and_protocol.md`** — Diferenciación automática hacia adelante con `DualArray` y protocolo unificado `DifferentiableModel` entre modelos DSGE, HANK BlockDAG, DFM nowcast y espacial/climático (`puremacro._autodiff`, `puremacro.core.protocol`).
- **`docs/es/smc_inference.md`** — Monte Carlo secuencial templado adaptativo vectorizado (SMC), mutación por gradientes Langevin/MALA y estimación de densidad marginal de datos (`puremacro.inference.smc`, `puremacro.dsge.hank_estimate`).
- **`docs/es/hank_ssj_and_aggregate_risk.md`** — Jacobianos de espacio de secuencias con `BlockDAG` composicional, transiciones HANK no lineales con Broyden dependiente del estado y perturbación de riesgo agregado de 2.º orden con reducción de momentos de corte transversal (`puremacro.dsge.ssj_dag`, `puremacro.dsge.hank_nonlinear`, `puremacro.dsge.occbin_nonlinear`).
- **`docs/es/sovereign_default.md`** — Default soberano cuantitativo con deuda de corto y largo plazo (Arellano, Chatterjee–Eyigungor), gradientes de curva de bonos con `DualArray`, paradas súbitas con restricción colateral de Mendoza y reestructuraciones con quita vs. extensión de vencimiento (`puremacro.sovereign`).
- **`docs/es/brief_sovereign_risk.md`** — Informe de política sobre riesgo soberano: estática comparativa ilustrativa de la probabilidad de reingreso, la volatilidad y la persistencia del ingreso en la calibración pública de Arellano, con intervalos del 95 % y cambios de malla junto a cada cifra (`python -m puremacro.examples.first_brief_sovereign --lang es`).
- **`docs/es/first_brief_fiscal.md`** — Informe de política fiscal: el multiplicador del gasto público con y sin holgura en los datos históricos de Ramey-Zubairy, con conjuntos de Anderson-Rubin para las celdas débiles, un experimento sin la Segunda Guerra Mundial y un diagnóstico de concentración (`python -m puremacro.examples.first_brief_fiscal --lang es`).
- **`docs/es/distributional_lp.md`** — Proyecciones locales funcionales, cuantílicas y distributivas con restricciones exactas de aditividad transversal y puentes de funciones de respuesta al impulso hacia HANK (`puremacro.lp.distributional`).
- **`docs/es/network_spatial_climate_iam.md`** — Agregación no lineal de redes de producción de 2.º orden de Baqaee–Farhi, álgebra de sombreros dinámica de migración espacial de Caliendo–Parro–Rossi-Hansberg, IAM climático espacial multirregional y exportación interactiva HTML5/SVG con `PolicyStudio` (`puremacro.trade.network_macro`, `puremacro.spatial.dynamic_hat`, `puremacro.climate.spatial_iam`, `puremacro.study.studio`).
- **`docs/es/vfi_continuous_projection.md`** — Programación dinámica en espacio de estados continuo: colocación con polinomios de Chebyshev y proyección Galerkin por elementos finitos con restricciones de endeudamiento de Fischer-Burmeister.
- **`docs/es/vfi_splines_and_sparse_grids.md`** — B-splines cúbicos que preservan forma, splines cuadráticos de Schumaker y mallas dispersas de Smolyak en alta dimensión ($d \in [2, 6]$).
- **`docs/es/dp.md`** — Programación dinámica declarativa (`puremacro.dp`): modelos como ecuaciones, compilados a VFI, EGM y DC-EGM, HJB en tiempo continuo y Krusell-Smith.
- **`docs/es/micro_data.md`** — El registro de fuentes de datos y los microdatos de encuestas con errores estándar de diseño (ACS, CPS, SCF, ENIGH), y el ejemplo de Aiyagari calibrado con la SCF.
- **`docs/es/text_analysis.md`** — Almacenamiento y exportación del corpus narrativo, el tokenizador multilingüe y las matrices documento-término dispersas.
- **`docs/es/dcegm.md`** — Método de Malla Endógena con Elección Discreta (DC-EGM) con filtrado rápido de Upper Envelope para programación dinámica no convexa.
- **`docs/es/vfi_continuous_equilibrium.md`** — Distribuciones de riqueza estacionarias continuas de Young (2010), conservación de masa y equilibrio general de Aiyagari con vaciado de mercados de factores.
- **`docs/es/vfi_continuous_transition.md`** — Dinámica de transición continua no lineal bajo choques MIT inesperados y solvers Quasi-Newton Broyden en espacio de secuencias.
- **`docs/es/vfi_analytic_gradients.md`** — Gradientes y jacobianos paramétricos mediante el teorema de la función implícita (IFT) para estimación estructural GMM/SMM, con cobertura de proyecciones de agente representativo y del equilibrio continuo canónico de Aiyagari.
- **`docs/es/deep_macro.md`** — Deep Macro y Redes Neuronales Informadas por la Física (PINNs) en puro NumPy para modelos dinámicos de ultra alta dimensión (10+ estados continuos) mediante muestreo ergódico.
- **`docs/es/spatial_and_trade_ge.md`** — Economía espacial cuantitativa y GE de comercio con gravedad: álgebra exacta de sombreros de Caliendo-Parro (2015) con eslabonamientos insumo-producto y aranceles, geografía económica de Allen-Arkolakis (2014) con movilidad laboral, aglomeración y congestión, y la tabla OCDE ICIO incluida con su atribución.
- **`docs/es/STRUCTURAL_VALIDATION_STATUS.md`** — Estado de validación de los solvers estructurales: contratos de aceptación, evidencia y límites pendientes, superficie por superficie, para los solvers DSGE y VFI.
- **`docs/es/dsge_stacked_newton.md`** — Newton-Krylov apilado en el tiempo sin matriz para sistemas de previsión perfecta (`puremacro.dsge.stacked_newton`): precondicionadores, regla de aceptación, comparación de horizontes y qué está validado y qué no.
- **`docs/es/trade_accounting.md`** — Contabilidad a precios de productor y de comprador del modelo de comercio multinacional (`puremacro.trade`): valoración de aranceles, ingresos fiscales, el cierre de ahorro externo fijo, el numerario y la comprobación independiente de dos países.
- **`docs/es/trade_welfare.md`** — Bienestar hicksiano de consumo (`compute_hicksian_welfare`): VE/VC por función de gasto entre dos equilibrios comerciales y la atribución exacta por extremos a precios, renta de los factores y transferencias fiscales.
- **`docs/es/trade_policy.md`** — Política arancelaria hicksiana (`metric="hicksian_ev"`) y recuperación auditada del equilibrio (`solve_policy_equilibrium`).
- **`docs/es/trade_continuation.md`** — Continuación auditada de parámetros y arranques múltiples en un objetivo exacto (`puremacro.trade.continuation`).
- **`docs/es/trade_stability.md`** — Diagnóstico de estabilidad local reducida de un tanteo de precios relativos de los factores (`puremacro.trade.stability`, experimental).
- **`docs/es/policy_simulators.md`** — Simuladores de política macroeconómica y laboratorios interactivos: equilibrio general de comercio cuantitativo de Caliendo-Parro (2015), transmisión monetaria HANK frente a RANK y laboratorios WebAssembly en el navegador.
- **`docs/es/trade_household.md`** — Preferencias del hogar con bienestar exacto por función de gasto (`puremacro.trade.household`): canastas fijas, demanda Cobb-Douglas, Stone-Geary y CES, matrices de Slutsky y puentes con los equilibrios de comercio.
- **`docs/es/trade_distributional.md`** — Incidencia distributiva en los hogares (`puremacro.trade.distributional`): EV y CV estáticas exactas de grupos de hogares a precios e ingresos dados, de equilibrio parcial por diseño.
- **`docs/es/trade_ces_newton.md`** — Newton por bloques exacto para tecnología CES anidada sobre la contabilidad consistente (`puremacro.trade.ces_newton`): jacobiano exacto, homotopía arancelaria y un certificado de flujos independiente.
- **`docs/es/trade_condensed.md`** — Modelo arancelario de Leontief condensado con un factor (`puremacro.trade.condensed`): condensación exacta de 2N, certificado de flujos brutos y medidas independientes del numerario.
- **`docs/es/trade_mrio.md`** — Tablas MRIO nativas (`puremacro.trade.mrio`): lectores de OCDE ICIO, FIGARO y EXIOBASE con procedencia, el contrato de regularización y la agregación exacta.
- **`docs/es/trade_dynamic.md`** — MRIO dinámico con capital específico por sector (`puremacro.trade.dynamic`): estados estacionarios, transiciones con previsión perfecta, aceptación del horizonte y el diagnóstico de determinación.
- **`docs/es/trade_gpu.md`** — Backends de hardware para comercio y GE espacial (`puremacro.trade.gpu`): jacobianos por lotes en PyTorch y Apple MLX, la política float64 y la continuación homotópica.
- **`docs/es/data_ecosystem.md`** — Ecosistema de datos macro globales: emisiones, transición energética, materias primas, estabilidad financiera internacional y constructores modulares de panel (`build_climate_panel`, `build_financial_panel`).
- **`docs/es/notebooks.md`** — Catálogo completo de cuadernos (00–76), arquitectura pedagógica de 7 secciones y suites de política aplicada.
- **`docs/es/dsge_build.md`** — Modelos DSGE desde ecuaciones, cargador de archivos `.mod`, poda de 2do orden, CLI `puremacro-dynare`, OccBin ZLB, relajación no lineal y MCMC bayesiano.
- **`docs/es/dsge_workflows.md`**, **`docs/es/dsge_nonlinear.md`**, **`docs/es/dsge_transitions.md`**, **`docs/es/dsge_global.md`** — Especificaciones no lineales, comandos deterministas ordenados, continuación y anuncios, políticas globales y auditorías de precisión local (versiones inglesas en `docs/`).
- **`docs/es/models.md`** — Modelos estructurales: HANK en el espacio de secuencias, algoritmo Fake News, transferencias focalizadas y búsqueda y emparejamiento DMP.
- **`docs/es/monetary_transmission.md`** — El simulador de transmisión monetaria HANK vs. RANK (`models.monetary_transmission`) y su laboratorio en navegador en JavaScript puro.
- **`docs/es/narrative_sign_svar.md`**, **`docs/es/honest_did.md`**, **`docs/es/smooth_lp.md`**, **`docs/es/hank_nonlinear.md`**, **`docs/es/gertler_karadi.md`**, **`docs/es/bvar_sv.md`** — las seis guías de las funciones 2.3.
- **`docs/es/var.md`** — VAR en forma reducida, identificación de SVAR (Cholesky, signos, narrativa, proxy/IV), FAVAR y bandas bootstrap.
- **`docs/es/lp.md`** — Guía de proyecciones locales (LP-HAC, LP-IV, LP dependiente de estado, LP de panel, `LPResult`).
- **`docs/es/spatial.md`** — Matrices de pesos espaciales, I de Moran / C de Geary, HAC espacial de Conley (corte transversal y proyecciones locales de panel), los modelos `sar` / `sem` / `sdm` / `slx`, la batería `lm_spatial_tests`, los impactos de LeSage-Pace (`spatial_effects`), paneles espaciales (`spatial_panel`), proyecciones locales espaciales (`spatial_lp`), DiD robusto a desbordamientos (`did.spatial_did`) y VI shift-share con errores de Adão-Kolesár-Morales.
- **`docs/es/gvar.md`** — VAR Global (Pesaran-Schuermann-Weiner): bloques VARX* por país, variables estrella ponderadas por comercio, solución apilada y GIRF (`var.gvar`).
- **`docs/es/did.md`** — Diferencias en diferencias modernas (Callaway-Sant'Anna, Sun-Abraham, Borusyak-Jaravel-Spiess, DiD sintético).
- **`docs/es/nowcast.md`** — Nowcasting del PIB (modelos de factores dinámicos de frecuencias mixtas, bordes irregulares, descomposición de noticias).
- **`docs/es/climate.md`** — Macroeconomía del clima: simulador hacia adelante del modelo DICE de Nordhaus y contabilidad del coste social del carbono.
- **`docs/es/forecast.md`** — Pronóstico macroeconómico penalizado: Elastic Net y Lasso Adaptativo mediante descenso por coordenadas.
- [Evaluación de pronósticos y revisiones del PIB](docs/es/forecast_evaluation.md) — La versión en desarrollo evalúa cuantiles predictivos y compara los datos iniciales y revisados con ediciones históricas.
- [Incertidumbre en la clasificación de pronósticos](docs/es/forecast_rankings.md) — Compara modelos con las mismas fechas y países mediante intervalos bootstrap por bloques para diferencias pareadas.
- **`docs/es/reporting.md`** — Exportación para publicaciones (tablas LaTeX, Typst, Markdown, estrellas de significancia).
- **`docs/es/tablet.md`** — Ejecución en iPad, Juno y WebAssembly, con descarga de cómputo a Google Colab.
- **`docs/es/local_llm.md`** — Modelos de lenguaje locales (`puremacro.llm`) en iPad, Mac, Windows, Linux y Colab: motores, la escalera de modelos Qwen3, modos y la caché de completados distribuible.
- **`docs/es/benchmarks.md`** — Rendimiento y pruebas comparativas de velocidad computacional entre motores econométricos.
- **`docs/es/national_accounts.md`** — Extracción de cuentas nacionales trimestrales de la OCDE, deflactores e identidades contables.
- **`docs/es/real_time_data.md`** — Añadas de datos en tiempo real, triángulos de revisión y contraste de noticia frente a ruido de Mankiw-Shapiro.
- **`docs/es/long_panel.md`** — Panel largo histórico de cuentas nacionales (series empalmadas por ratio de España y Japón).
- **`docs/es/examples_gallery.md`** — Galería exhaustiva con el estado de ejecución y gráficos de los ejemplos del paquete.
- **`docs/es/ADVISORY.md`** — Avisos de corrección: versiones publicadas que devolvieron un número equivocado y condición de anulación.
- **`ARCHITECTURE.md`** — Mapa de módulos, niveles de estabilidad, contrato con Pyodide, estándar de objetos de resultado.
- **`CHANGELOG.md`** — Diferencias por versión, incluidas las refactorizaciones internas.
- **Docstrings por función** como referencia canónica; el docstring de módulo de cada subpaquete explica su alcance.

## Convenciones

- **API pública por subpaquete** curada mediante `__init__.py::__all__`; el paquete de nivel superior `puremacro` reexporta `__version__`, `load`, `dynare`, `build_climate_panel` y `build_financial_panel`.
- **Objetos de resultado como dataclass congelado** para cualquier estimador que devuelva 3 o más campos o diagnósticos no triviales (véase `ARCHITECTURE.md` § Result-object standard). Los DataFrames con columnas nombradas quedan exentos.
- **Errores de diagnóstico en lugar de resultados silenciosos incorrectos** — `X'X` singular, Σ no definida positiva, violaciones de la condición de Blanchard-Kahn y replicaciones bootstrap mal condicionadas generan excepciones o advertencias que identifican la función invocante y la causa probable.

## Datos incluidos y atribución

puremacro tiene licencia MIT, pero el wheel incluye además una tabla adaptada de
las **tablas insumo-producto entre países de la OCDE (ICIO)** (edición 2023, año
de referencia 2019), para que `puremacro.trade` se calibre sin pedirle un
archivo. Las condiciones de uso de la OCDE permiten reutilizar y adaptar los
datos citando la fuente.

**Si publica resultados calculados con ella, cite a la OCDE** — «OECD (2023),
OECD Inter-Country Input-Output Tables, http://oe.cd/icio» — y no a puremacro.
La OCDE no está afiliada a este proyecto ni lo respalda. La licencia MIT cubre el
código de puremacro, no estos datos de terceros.

El aviso completo, con la concordancia, la regla de países, las sumas de
verificación y la orden que reconstruye el archivo, se distribuye como
`puremacro/trade/_datafiles/SOURCES.md`.

## Estado

**PureMacro 7.5.0** incluye `puremacro.trade` y sus módulos MRIO, reincorporados
en 5.2.0, junto con las adiciones y correcciones del
[historial de cambios](CHANGELOG.md). Instale la
[distribución disponible en PyPI](https://pypi.org/project/puremacro/). La versión 4.8.1 es la última con los estudios de investigación
retirados en 5.x (`pip install "puremacro<5"`). Los [niveles de estabilidad](ARCHITECTURE.md#stability-tiers)
identifican las superficies estables, experimentales y de soporte limitado.
Los cálculos estructurales tienen [límites de validación](docs/es/STRUCTURAL_VALIDATION_STATUS.md)
adicionales.

La CI ejecuta la suite predeterminada en tres sistemas operativos y Python 3.11–3.14,
el contrato estático de Pyodide, las comprobaciones de API pública y versión, la
sintaxis de la versión mínima de Python y `mkdocs build --strict`. Pages se
despliega con los cambios en `main`. La publicación en PyPI por etiqueta espera
a la CI y a las pruebas lentas, de referencia y de replicación; la ejecución
completa de cuadernos corre semanalmente y bajo demanda. Véase el
[procedimiento de publicación](RELEASING.md). Ejecute `python tools/release_check.py`
localmente antes de etiquetar; las comprobaciones de la galería de ejemplos y de
Pyodide real siguen siendo opcionales.

Cuando una versión publicada devolvió un número equivocado, queda registrado en **[`docs/es/ADVISORY.md`](docs/es/ADVISORY.md)**, junto con la condición bajo la cual el error se anula, para que pueda descartar su propia estimación.

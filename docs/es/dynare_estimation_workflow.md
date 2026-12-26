> 🇬🇧 [English](../dynare_estimation_workflow.md) · 🇪🇸 Español

# Estima la persistencia de la inflación desde un archivo de Dynare

[Descargar el cuaderno](tutorials/dynare_estimation_workflow.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

¿Qué tan persistente fue la inflación de Estados Unidos en los últimos 28 años
de la muestra de Smets y Wouters? Estima una autorregresión, comprueba el
resultado por mínimos cuadrados y evalúa un modelo de 40 ecuaciones con las
siete variables observadas. El mismo comando permite optimizar o evaluar la
verosimilitud en un vector dado.

Instala la versión de desarrollo con `python -m pip install -e .` desde la raíz
del repositorio. Ejecuta las celdas en orden. PureMacro incluye las observaciones
y los valores de referencia. El ejercicio en Python funciona sin conexión a
internet y sin instalar Dynare.

## 1. Elige las fechas y la función de verosimilitud

Usa la inflación trimestral del deflactor del PIB, medida como 100 veces la
diferencia logarítmica, de los [archivos de réplica de Smets y Wouters](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586).
El ejemplo AR(1) es una especificación didáctica independiente. En
\(\pi_t=(1-\rho)\mu+\rho\pi_{t-1}+\epsilon_t\), \(\mu\) es la media de
largo plazo y \(\epsilon_t\) es una innovación gaussiana con desviación
estándar \(\sigma\). Cada fila de `estimated_params` indica el nombre,
el valor inicial y las dos cotas.

```python
import numpy as np
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data

data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
print(data["infl"].head())
program = """var infl;
varexo e;
parameters rho mu;
rho=.55; mu=.7;
model(linear);
    infl=(1-rho)*mu + rho*infl(-1) + e;
end;
shocks;
    var e; stderr .4;
end;
varobs infl;
estimated_params;
    rho,.55,-.96,.96;
    mu,.7,-1,3;
    stderr e,.4,.05,2;
end;
estimation(order=1,mode_compute=8,mh_replic=0,cova_compute=0,first_obs=41,nobs=116,presample=4,lik_init=1,nograph);
"""
report = inspect_mod(program, ordered=True, data=data)
assert report.exit_code == 0, report.summary()
print(report.statements[-1].effective_options)
```

El lector selecciona **etiquetas trimestrales e incluye ambos extremos**.
Dentro de `estimation`, `first_obs=41` cuenta desde uno a partir de la
primera fila de los datos suministrados. Las 116 observaciones elegidas
comienzan en 1976Q1. El filtro se inicializa en la distribución estacionaria y
usa los primeros cuatro trimestres para actualizar el estado. Con `presample=4`
la log verosimilitud suma solo los términos de 1977Q1 a 2004Q4. El primer
pronóstico evaluado ya incorpora la inflación observada de 1976Q4.

## 2. Evalúa los valores iniciales y estima el modelo

```python
fixed = program.replace("mode_compute=8", "mode_compute=0")
baseline = load_mod(fixed, command_mode="ordered")
start = baseline.execute_mod_commands(ordered=True, data=data).estimation
model = load_mod(program, command_mode="ordered")
results = model.execute_mod_commands(ordered=True, data=data)
fit = results.estimation
print(start.summary())
print(fit.summary())
print(fit.log_scores.nsmallest(3))
print(results.invocations[-1].input_fingerprint)
assert fit.initial_log_likelihood == start.log_likelihood
assert len(fit.observations) == 116 and len(fit.log_scores) == 112
assert fit.log_likelihood > start.log_likelihood
```

`mode_compute=0` evalúa los valores iniciales declarados. `mode_compute=8`
maximiza la verosimilitud condicional con la implementación de Nelder–Mead
con cotas de SciPy. La log verosimilitud sube de −40.684191 a −12.336832.
La persistencia estimada es aproximadamente 0.878. Si la inflación supera
la media en un punto, el pronóstico para el siguiente trimestre supera
la media en unos 0.878 puntos.

`fit.forecasts` contiene los pronósticos por fecha de destino, incluidos los
trimestres de la premuestra. Los valores más bajos de `fit.log_scores` indican
las observaciones con menor densidad predictiva. Los parámetros aprovechan
toda la ventana de estimación, así que son diagnósticos dentro de la muestra.
`fit.metadata` registra las opciones, las fechas, las versiones de programas,
las huellas de los archivos fuente y la huella de la ejecución. Esta última
incluye los datos seleccionados y su índice. El modelo original conserva los
valores de sus parámetros.

## 3. Comprueba el óptimo de forma independiente

Con una premuestra de al menos una fila y sin error de medición en la inflación,
la maximización de la verosimilitud condicional gaussiana se reduce a una regresión
sobre una constante y la inflación rezagada un trimestre. El intercepto es
\((1-\rho)\mu\). Para estimar la varianza, divide la suma de residuos al
cuadrado entre 112. Antes de usar la regresión sin restricciones como referencia,
comprueba que ninguna cota sea vinculante.

```python
assert not fit.parameters.at_bound.any()
y = data.loc["1976Q1":"2004Q4", "infl"].to_numpy()
target, lag = y[4:], y[3:-1]
X = np.column_stack((np.ones(len(lag)), lag))
intercept, rho = np.linalg.lstsq(X, target, rcond=None)[0]
residual = target - intercept - rho * lag
sigma = np.sqrt(np.mean(residual**2))
exact = [rho, intercept / (1 - rho), sigma]
log_likelihood = -len(lag) * (1 + np.log(2 * np.pi * sigma**2)) / 2
np.testing.assert_allclose(fit.estimates, exact, rtol=0, atol=5e-7)
np.testing.assert_allclose(fit.log_likelihood, log_likelihood, rtol=0, atol=1e-8)
print(fit.parameters.round(6))
print(round(log_likelihood, 8))
```

| Cantidad | PureMacro | Dynare 7.2 en Octave 11.3 |
| --- | ---: | ---: |
| Persistencia | 0.877752 | 0.877748 |
| Media en puntos trimestrales | 0.791659 | 0.791674 |
| Desviación estándar de la innovación | 0.270147 | 0.270145 |
| Log verosimilitud | −12.33683187 | −12.33683188 |

Las dos implementaciones usan distintas inicializaciones del simplex y
reglas de parada. Una búsqueda que converge aporta evidencia de un óptimo local.
**La identificación sigue sin comprobarse.** Si dos coeficientes aparecen solo
como suma, por ejemplo, muchas parejas generan la misma verosimilitud.
Tras la optimización, `fit.metadata["score_rank"]` indica el rango numérico
de la matriz de derivadas de las contribuciones por fecha a la log verosimilitud.
Cada columna no nula se normaliza a norma uno. Si el número de valores
singulares que superan la millonésima parte del mayor es menor que el número
de parámetros estimados, el programa emite una advertencia. El rango completo
no garantiza la unicidad. Revisa las cotas vinculantes y prueba otros valores
iniciales antes de interpretar un modelo más complejo.

## 4. Evalúa un modelo estructural de referencia

`sw07_likelihood_program()` construye un ejercicio independiente cuyo código
puedes revisar. Parte de la [implementación de Pfeifer](https://github.com/JohannesPfeifer/DSGE_mod/tree/master/Smets_Wouters_2007)
incluida en el paquete. Conserva las ecuaciones lineales y el bloque de estado
estacionario, elimina anotaciones de presentación y una asignación inicial sin
uso a `cbeta`, y declara los 36 valores de la moda posterior archivada como
valores iniciales fijos. La ecuación local del factor de descuento se conserva.
El comando evalúa la **verosimilitud** en ese punto, sin actualización bayesiana.

```python
from puremacro.dsge import benchmark_sw07, sw07_likelihood_program

sw = sw07_likelihood_program().replace(
    "estimation(", "estimation(smoother,filtered_vars,forecast=12,"
)
print(sw[sw.rindex("varobs "):])
panel = data.rename(columns={
    "gdp_growth": "dy", "cons_growth": "dc", "inv_growth": "dinve",
    "wage_growth": "dw", "log_hours": "labobs", "infl": "pinfobs", "ffr": "robs",
})
solved = load_mod(sw, command_mode="ordered")
evaluation = solved.execute_mod_commands(ordered=True, data=panel).estimation
check = benchmark_sw07("authors")
assert check.passed and not evaluation.optimized
np.testing.assert_allclose(evaluation.log_scores, check.log_scores, atol=1e-8, rtol=0)
np.testing.assert_allclose(
    evaluation.smoothed_shocks[check.smoothed_shocks.columns],
    check.smoothed_shocks, atol=1e-8, rtol=0,
)
print(len(evaluation.parameters), evaluation.log_likelihood)
print(evaluation.forecast_mean[panel.columns].head(4))
```

El ejercicio comprueba siete innovaciones inferidas durante 156 trimestres.
La tabla muestra los primeros cuatro de doce trimestres proyectados con
los parámetros archivados y los datos disponibles hasta 2004T4.
Aquí se evalúan los 156 trimestres históricos. La log verosimilitud es aproximadamente
−822.747809. Consulta la [comparación entre programas](dynare_comparison.md)
para conocer las referencias independientes de Dynare. Comparar los dos
totales de esta lección mezclaría muestras diferentes y conjuntos distintos
de variables observadas.

## 5. ¿Qué sabíamos en cada fecha?

Vuelve a la inflación observada. El modelo `price_signal.mod` separa una
tasa persistente de un error de medición transitorio. Para aislar el efecto
de la información, fija la persistencia en 0.8, la media en 0.7 y las
desviaciones estándar del choque y del error en 0.3 y 0.2.
Con `filtered_vars,smoother,forecast=8` el programa calcula tres estimaciones
de la tasa y un pronóstico de ocho trimestres.

```python
from importlib.resources import files
import puremacro as pm

source = files("puremacro.dsge").joinpath("_references/price_signal.mod")
print(source.read_text().split("estimation(")[-1])
run = pm.load(source).run(data=data)
signal = run.estimation
chosen = run.invocations[-1].selected_result
print(chosen.smoothed_variables.head(3))
print(chosen.forecast_mean)
np.testing.assert_allclose(
    signal.observations.infl,
    signal.smoothed_variables.infl + signal.smoothed_measurement_errors.infl,
    atol=1e-12,
)
np.testing.assert_allclose(
    signal.filtered_variables.infl.iloc[:-1], signal.forecasts.infl.iloc[1:],
    atol=1e-12,
)
np.testing.assert_allclose(signal.forecast_mean.loc[1, "infl"], .581607, atol=1e-6)
np.testing.assert_allclose(signal.forecast_std.loc[1, "infl"], .3)
np.testing.assert_allclose(signal.forecast_std_me.loc[1, "infl"], np.hypot(.3, .2))
```

En 1976T1, `updated_variables` estima 1.044 con las observaciones disponibles
hasta ese trimestre. La muestra completa permite revisar la estimación a
1.082 en `smoothed_variables`. La diferencia entre el dato y esa revisión
aparece en `smoothed_measurement_errors`. El choque estructural estimado
está en `smoothed_shocks`.

Como en [Dynare](https://www.dynare.org/manual/the-model-file.html),
`filtered_variables` usa la **fecha de elaboración** del pronóstico.
Su primera fila es la predicción para 1976T2 realizada en 1976T1.
`forecasts` usa la **fecha objetivo** de cada observable.
La lista `gap infl` tras el comando selecciona endógenas para el informe
y los CSV. El resultado completo conserva también `trend_infl`.

`forecast_mean` comienza un trimestre después de la muestra, en 2005T1.
El pronóstico es 0.582 y su desviación estándar es 0.3 al fijar el estado
terminal. `forecast_std_me` incorpora el error de medición y eleva esa cifra
a 0.361. Para evaluar datos posteriores mediante `score_holdout`, el filtro
integra además la incertidumbre sobre el estado y actualiza la predicción
con cada nueva observación.

Con el mismo archivo, Dynare 7.2 en Octave 11.3 y PureMacro difirieron
en menos de \(10^{-12}\) en 1 340 valores, incluidas las bandas de pronóstico
del 90 %. El programa `tools/reference_validation/export_dynare_price_signal.py`
regenera la referencia desde el repositorio.

## 6. ¿Quién toma el logaritmo?

Usa los mismos datos observados de inflación para estimar una ley no lineal
para el cambio bruto trimestral de precios \(G_t=P_t/P_{t-1}\). Cuando
\(G_t=\mu^{1-\rho}G_{t-1}^{\rho}\exp(\epsilon_t)\), el logaritmo natural
permite comprobar la aproximación de primer orden. La fuente reporta 100
veces la diferencia de logaritmos. Divide entre 100 para obtener el logaritmo
del cambio bruto y aplica la exponencial para recuperar su nivel.

Con `loglinear`, proporciona niveles positivos. Con `loglinear,logdata`,
proporciona logaritmos naturales. Conserva la misma convención al usar
`score_holdout`. Toda variable endógena debe tener un estado estacionario
finito y positivo en cada vector aceptado. Los datos y pronósticos endógenos
del resultado están en logaritmos naturales. Las desviaciones estándar de
los errores de medición se expresan en esas mismas unidades.

```python
program = """
var gross;
varexo innovation;
parameters rho mu;
rho=.6;
mu=1.01;
model;
    gross = mu^(1-rho)*gross(-1)^rho*exp(innovation);
end;
steady_state_model;
    gross = mu;
end;
shocks;
    var innovation; stderr .004;
end;
varobs gross;
estimated_params;
    rho,.5,-.95,.95;
    mu,1.006,1.002,1.015;
    stderr innovation,.003,.0001,.01;
end;
estimation(order=1,loglinear,mode_compute=8,mode_check,
           first_obs=41,nobs=100,presample=2,forecast=3,nograph);
"""
logs = (data[["infl"]] / 100).rename(columns={"infl": "gross"})
levels = np.exp(logs)
study = load_mod(program, command_mode="ordered")
gross_fit = study.execute_mod_commands(ordered=True, data=levels).estimation
print(gross_fit.parameters)
section = gross_fit.mode_check.loc["rho"]
print(section[["log_likelihood", "at_estimate"]].iloc[8:13])

logged_program = program.replace("loglinear", "loglinear,logdata")
logged = load_mod(logged_program, command_mode="ordered")
logged_fit = logged.execute_mod_commands(ordered=True, data=logs).estimation
np.testing.assert_allclose(gross_fit.log_scores, logged_fit.log_scores, atol=1e-5)
future = gross_fit.score_holdout(levels.iloc[140:])
np.testing.assert_allclose(future.observations, logs.iloc[140:], atol=1e-12)
print(future.forecasts.head())
```

Las primeras 100 observaciones seleccionadas terminan en 2000T4. Los 16
trimestres siguientes evalúan pronósticos a un periodo con parámetros fijos.
Multiplica por 100 el pronóstico en logaritmos para expresarlo en puntos
porcentuales trimestrales. La exponencial de la media condicional en
logaritmos da una media geométrica que puede diferir de la media aritmética
condicional del nivel.

`mode_check` mantiene fijas las demás estimaciones y devuelve hasta 21 puntos
por parámetro en una malla de Python. Grafica una sección con
`section.log_likelihood.plot()`. Para una estimación bayesiana compara
`log_likelihood` con `log_joint`. Si falta una densidad, revisa el estado
del cálculo o del soporte. Un máximo en una sección no demuestra
identificación conjunta. Los extremos de la malla pueden diferir de Dynare.

**Un modelo de investigación sin cambios.** El archivo original
`schorfheide_2000.mod` de Dynare 7.2 usa `loglinear,logdata` sobre 192
observaciones trimestrales de inflación y crecimiento del producto real
por habitante entre 1950T1 y 1997T4. Los
[datos de replicación del autor](https://doi.org/10.15456/jae.2022314.0708799949)
se encuentran en un script de MATLAB. La herramienta de comparación comprueba
la huella digital del archivo, lee su tabla numérica y pasa un DataFrame
a `pm.dynare`. La biblioteca nunca ejecuta ese script.

La mayor diferencia absoluta entre las nueve estimaciones de la moda local
fue inferior a \(1.6\times10^{-5}\) frente a Dynare 7.2. En Python se
ejecutaron dos cadenas de 20 000 propuestas cada una. En Octave el cálculo
terminó tras la estimación de la moda. La comparación solo cubre las modas
locales. La densidad a priori de la persistencia del crecimiento monetario
tiene un polo en cero. Antes de interpretar el resultado, revisa el
comportamiento de las cadenas y la sensibilidad a la distribución a priori.
En este caso PureMacro omite la aproximación de Laplace.

Para reproducir la comparación desde el repositorio, revisa primero ambos
archivos originales del ejemplo de Dynare. El paso opcional de referencia
ejecuta Octave y Dynare.

```bash
python tools/reference_validation/compare_dynare_schorfheide.py /path/to/dynare-7.2/examples/estimation --dynare /path/to/dynare/matlab --trusted --outdir schorfheide-review
```

## 7. ¿Qué cambia si conservamos los niveles?

Usa las mismas variaciones brutas de precios, muestra y ecuaciones de la
sección 6. Quita `loglinear` y estima la aproximación de primer orden en
niveles. Para cada par \((\mu,\rho)\), PureMacro calcula el estado
estacionario y vuelve a obtener la regla de decisión. Aquí el estado
estacionario es \(\mu\), de modo que

\[
G_t-\mu \simeq \rho(G_{t-1}-\mu)+\mu\epsilon_t.
\]

La escala de la innovación observada depende ahora de la media estimada.
Al condicionar en las dos primeras observaciones, podemos verificar el
resultado por mínimos cuadrados ordinarios. Divide la desviación estándar
de los residuos entre el estado estacionario para recuperar la desviación
estándar del choque estructural.

```python
level_program = program.replace(
    "loglinear,mode_compute=8,mode_check",
    "mode_compute=5,silent_optimizer,cova_compute=0,mh_replic=0",
)
study = load_mod(level_program, command_mode="ordered")
level_fit = study.execute_mod_commands(ordered=True, data=levels).estimation
print(level_fit.estimates, level_fit.metadata["linearization_point"])

g = levels.gross.iloc[40:140].to_numpy()
X = np.column_stack([np.ones(98), g[1:-1]])
intercept, persistence = np.linalg.lstsq(X, g[2:], rcond=None)[0]
long_run = intercept / (1 - persistence)
residuals = g[2:] - (intercept + persistence * g[1:-1])
shock_sd = np.sqrt(np.mean(residuals**2)) / long_run
np.testing.assert_allclose(
    level_fit.estimates, [persistence, long_run, shock_sd], rtol=0, atol=4e-7
)
assert abs(level_fit.log_likelihood - 436.12067484) < 1e-6
print(level_fit.forecast_mean)
```

Los 98 trimestres evaluados van de 1976Q3 a 2000Q4. La persistencia es
cercana a 0.8915, la variación bruta de precios de largo plazo es 1.00896
y la desviación estándar de la innovación es 0.00280. La log-verosimilitud
es 436.12067484. Dynare 7.2 obtuvo 436.12067390 con el mismo modelo en
niveles y los mismos datos. Compara verosimilitudes en unidades comunes.
Al logaritmo de la densidad de \(\log G_t\) hay que sumarle el ajuste
de jacobiano \(-\log G_t\) para expresarlo en términos de \(G_t\).
Aun con ese ajuste, la linealización en niveles y el cálculo en logaritmos
dan aproximaciones distintas.

`mode_compute=5` usa una versión nativa de la búsqueda de Ratto. El producto
exterior de los vectores de derivadas de la log-verosimilitud por fecha
orienta un paso conjunto. Las búsquedas unidimensionales con `csminwel`
ajustan cada parámetro. Revisa `optimizer_sweeps`, `projected_gradient`
y `optimizer_rejections` en `level_fit.metadata`. Los pasos y criterios
de parada pueden diferir de Dynare. El optimizador no certifica la
identificación. Para la inferencia bayesiana, PureMacro verifica la
curvatura por separado mediante diferenciación numérica.

La opción `silent_optimizer`, sin valor, suprime los mensajes de avance
del registro `puremacro.dsge._ordered_estimation`. Se pueden ver al activar
el nivel INFO. Se conservan las advertencias y el resultado final. En ambos
casos el cálculo se realiza sin guardar archivos intermedios.

Para repetir la comparación independiente desde el repositorio, usa una
carpeta nueva.

```bash
python tools/reference_validation/export_dynare_levels.py levels-review --dynare /path/to/dynare/matlab
```

## Alcance y reproducción

- Para un modelo afín usa `model(linear)`, una sola declaración `varobs` y un bloque
  `estimated_params` sin distribuciones a priori. Especifica un valor inicial
  finito para cada parámetro estructural o desviación estándar. Las ecuaciones
  deben ser afines en las variables endógenas y los choques, incluidas las
  referencias a expresiones locales. Las funciones exclusivas de los parámetros
  pueden ser no lineales. Usa nombres distintos para parámetros y definiciones
  locales. Asigna los parámetros fuera de los bloques de inicialización y
  estado estacionario. Las desviaciones estándar fijas deben ser positivas.
  `stderr e`
  indica la desviación estándar de un choque y se reporta como `SE_e`.
  `stderr infl` indicaría un error de medición independiente, reportado como
  `ME_infl`. Para optimizar, da cotas finitas ordenadas y cotas inferiores
  estrictamente positivas para las desviaciones estándar.
- Usa un DataFrame numérico en orden cronológico con una fila por
  periodo. Se comprueba el calendario desde la primera fila hasta el final
  de la muestra. Un hueco antes de `first_obs` desplazaría la ventana.
  Usa enteros consecutivos, trimestres como `1976Q1` o `1976-Q1`, un
  `PeriodIndex` o un `DatetimeIndex` regular de pandas. Se rechazan otros
  formatos. Si pasas un DataFrame, este sustituye al archivo declarado en
  `estimation(datafile='archivo.csv')`. Para leer el archivo, usa
  `data=Path("curso")` en el [ejemplo del curso](dynare_posterior.md) o elige
  la carpeta que contiene tus datos. La ruta parte de la carpeta del modelo.
  El CSV debe quedar dentro de la carpeta que autorizas, incluso al resolver
  enlaces simbólicos. Usa UTF-8, nombres de columna distintos y, si deseas,
  una columna inicial `date`. Si la omites, el programa cuenta filas consecutivas.
  Si omites `data=`, la inspección indica `DATA_REQUIRED` sin abrir el CSV.
  Al leerlo, guarda su huella en `fit.metadata["source_hashes"]`.
  También puedes usar `datafile=historical` si hay un solo archivo
  `historical.csv` o `historical.mat` junto al modelo. Si hay varias
  versiones, especifica la extensión. El lector de MAT admite archivos
  numéricos v4 y de la familia v5. Cada observable debe tener un vector
  real, fila o columna, de igual longitud. En MAT se cuentan las filas
  desde uno. Se excluyen estructuras, celdas, archivos de resultados,
  scripts y MAT v7.3. El archivo debe quedar dentro de la carpeta autorizada.
- Se admite un único `estimation` al final. Los comandos anteriores de
  `calib_smoother` o `shock_decomposition` usan la calibración original.
  Revisa las opciones efectivas porque `first_obs` y `nobs` pueden heredarse.
  Usa `order=1`, `lik_init=1`, `prefilter=0`, `mh_replic=0` y `cova_compute=0`.
  Elige `mode_compute=0`, `5` u `8`. Si se omite el optimizador se usa
  la opción 5 solo con `mh_replic=0` explícito. Especifica `cova_compute=0`
  para la opción 5 sin distribuciones a priori. La ruta de máxima verosimilitud rechaza
  distribuciones a priori, correlaciones y bloques
  independientes de inicialización o cotas. Para estimar la moda y extraer muestras de la posterior
  con distribuciones a priori independientes sigue el
  [ejercicio bayesiano](dynare_posterior.md) con `cova_compute=1`.
- Cada evaluación requiere una solución estacionaria y matrices de covarianza
  de los errores de pronóstico definidas positivas en cada fecha, incluida la
  premuestra. El estimador las reconstruye a partir del modelo y rechaza
  cualquier regularización numérica que aplique el filtro general.
  Si falla un paso numérico, consulta `ModExecutionError.results.invocations`
  para localizar el comando y los resultados anteriores. El cálculo prescinde
  de inicialización difusa, extracciones de la posterior y errores estándar
  basados en el hessiano.

Para repetir la [estimación con Dynare](https://www.dynare.org/manual/the-model-file.html)
en una carpeta nueva, usa `octave-cli` e indica el directorio que contiene
`dynare.m`. El exportador añade `datafile=historical` al ejemplo del repositorio
y guarda los datos exactos, los registros, los resultados nativos y un resumen
JSON.

```bash
python tools/reference_validation/export_dynare_inflation.py inflation-review --dynare /path/to/dynare/matlab
```

> 🇬🇧 [English](../dynare_heterogeneity.md) · 🇪🇸 Español

# Hogares heterogéneos en programas de Dynare

[Descargar el cuaderno](tutorials/dynare_heterogeneity.ipynb)

PureMacro permite calibrar las decisiones de los hogares y la distribución estacionaria sobre una malla, y calcular respuestas de primer orden a choques presentes y anticipados. El lector admite una sola `heterogeneity_dimension`, un bloque de hogares y otro de ecuaciones agregadas. Los comandos compatibles se ejecutan en Python.

## Ejemplos

Las rutas corresponden al directorio `examples/heterogeneity` de una distribución local del código fuente de Dynare 7.2. Los ejemplos y los archivos MAT son insumos externos.

Sea \(G_{t,s}\) la respuesta en la fecha \(t\) al anuncio de hoy de un choque unitario para la fecha \(s\). La columna \(s=0\) corresponde a una innovación inmediata. Compare esta columna para distintos horizontes antes de interpretar la respuesta de largo plazo.

```python
from pathlib import Path
import puremacro as pm

directory = Path("dynare-7.2/examples/heterogeneity")
source = directory / "krusell_smith_1998_steady_state.mod"
report = pm.dynare.inspect(source)
assert report.exit_code == 0, report.summary()
study = pm.dynare(source)
ss = study.stationary
print(ss.parameters["beta"], ss.aggregate_residual)
print(ss.binding_nodes, ss.distribution.sum())
print(study.simulation.irfs["Y_eps_Z"][:5])
```

En la malla declarada, el mercado de capital se equilibra con un factor de descuento cercano a 0.981692. La versión que carga un archivo MAT usa otra malla y otra calibración. Indique explícitamente el directorio para leerlo.

```python
loaded = pm.dynare(directory / "krusell_smith_1998.mod", data=directory)
print(loaded.stationary.household_residual)
print(loaded.solution.G["K"]["eps_Z"][:5, :5])
```

Las filas y columnas de `G[variable][shock]` corresponden a la fecha de respuesta y la del choque, ambas desde cero. Cada entrada mide la respuesta a un choque unitario conocido desde el inicio. La función impulso-respuesta convencional usa la primera columna multiplicada por la desviación estándar declarada y empieza en el impacto. El ejemplo de noticias especifica una secuencia determinista.

```python
news = pm.dynare(directory / "hank_two_assets.mod", data=directory)
print(news.simulation.news)
print(news.simulation.levels[["Y", "K", "pi"]])
print(news.solution.linear_residual, news.solution.warnings)
```

Los dos ejemplos HANK con un activo solicitan 1,000 periodos aleatorios. La inspección ordinaria señala `HETEROGENEITY_STOCHASTIC_PATH`. La ejecución ordinaria se detiene en ese comando con `ModExecutionError`. Su atributo `results` conserva el estado estacionario y la solución en el espacio de secuencias. Para obtener respuestas teóricas y la covarianza de la media móvil finita, use el modo teórico.

```python
theory = pm.dynare.theoretical(directory / "hank_one_asset_steady_state.mod")
print(theory.omissions)
print(theory.solution.covariance)
print(theory.irfs["Y_G"][:5])
```

La invocación de la simulación registra `partial`, los periodos solicitados y un valor efectivo de cero. No se genera una historia aleatoria. `commands_executed` enumera los comandos completados.

## Refinar un estado cargado

Al cargar un MAT, PureMacro conserva por omisión las decisiones originales. Para volver a resolver el equilibrio estacionario con **los mismos parámetros y la misma malla**, use `refine_steady_state=True` en `pm.dynare` o `pm.dynare.theoretical`. El ajuste se realiza en memoria después de validar el archivo. El método de Newton mueve simultáneamente las decisiones, la distribución y los niveles agregados. Antes de devolver el resultado se recalcula la distribución invariante y se exige un error máximo de 1e-9. Si falla el ajuste, se detiene la ejecución. Esta opción solo se aplica a `heterogeneity_load_steady_state`.

```python
refined = pm.dynare(directory / "hank_two_assets.mod", data=directory, refine_steady_state=True)
print(refined.loaded_stationary.household_residual, refined.stationary.household_residual)
print(refined.stationary.minimum_multiplier, refined.stationary.minimum_slack)
print(refined.stationary.outside_grid_mass)
print(refined.solution.horizon_diagnostics[["impact_Y", "condition_lower_bound", "within_tolerance"]])
```

`loaded_stationary` conserva el estado validado y `stationary` contiene el que se usa para linealizar. En el modo teórico, ambos se consultan en `theory.results`. El multiplicador mínimo mide el menor residuo de Euler en los nodos con restricción activa. La holgura mínima se mide en los nodos restantes. Si uno de los dos conjuntos está vacío, se omite su entrada. `outside_grid_mass` mide la masa estacionaria cuyas decisiones rebasan los extremos de la malla.

## Comparar horizontes y usar innovaciones observadas

`solution.horizon_diagnostics` vuelve a resolver el sistema agregado al 50%, 75% y aproximadamente 117% del horizonte solicitado, cuando caben la secuencia anunciada y el sistema. Se comparan hasta diez periodos iniciales, a lo sumo la mitad del horizonte original. Cada trayectoria debe diferir como máximo en 1e-6 más el 1% de su máximo absoluto en esa ventana. `impact_Y` mide la desviación inicial del producto para las noticias anunciadas. `impact_Y_eps_Z` usa una innovación unitaria sin multiplicar por su desviación estándar. `horizon_stable` vale `False` si falla alguna comparación y `None` si no se pudo plantear ninguna. Superar esta prueba local no garantiza convergencia al horizonte infinito.

Para un modelo con choques estocásticos se pueden aplicar las respuestas a **innovaciones estructurales observadas**. El archivo del usuario debe incluir una columna por choque agregado, sin estandarizar, y una fecha por periodo consecutivo en orden creciente. En el modelo HANK con un activo las columnas son `G`, `markup` y `rstar`. El usuario determina la frecuencia y la identificación de los choques. El filtro supone innovaciones nulas antes de la muestra y devuelve desviaciones de los niveles estacionarios. Aplica la primera columna de cada matriz de respuestas por convolución causal. Rechaza las trayectorias de noticias y los resultados con `horizon_stable=False`.

```python
import pandas as pd

innovations = Path("observed_structural_innovations.csv")
if innovations.is_file():
    observed = pd.read_csv(innovations, index_col=0)
    deviations = theory.solution.filter_innovations(observed)
    print(deviations.head())
```

## Alcance y comprobaciones

* Se admiten un choque de Markov, una o dos decisiones rezagadas, términos futuros separables, cotas inferiores numéricas de la forma `⟂ a >= 0` y sumas como `SUM(a)` en las ecuaciones agregadas. Los términos como `c(+1)^(-1/eis)` se evalúan sobre la malla futura antes de calcular la esperanza. Los adelantos y rezagos se limitan a un periodo.
* El orden admitido es `heterogeneity_compute_steady_state(variable=...)` o `heterogeneity_load_steady_state(filename=...)`, seguido opcionalmente de `heterogeneity_solve(truncation_horizon=...)` y `heterogeneity_simulate`. Use choques independientes con `stderr` o intervalos sin traslapes con `periods` y `values`. Estos últimos producen niveles de primer orden hasta la fecha final de los choques.
* Dentro de `verbatim` se admite una gramática restringida de asignaciones numéricas, construcción de mallas y campos de valores iniciales. Incluye `struct`, `rouwenhorst`, `linspace`, `logspace`, `reshape`, `ones`, `size`, aritmética elemento por elemento y algunas funciones escalares. La desviación estándar de Rouwenhorst es incondicional en logaritmos y la media estacionaria en niveles es uno. No se ejecutan programas externos ni funciones arbitrarias.
* Los niveles agregados iniciales permanecen fijos. Se ajustan los parámetros libres por mínimos cuadrados con cotas para satisfacer las ecuaciones objetivo o, por omisión, las que contienen sumas. Cada etiqueta objetivo debe corresponder a una ecuación. Se exige que el optimizador converja y que el jacobiano de los objetivos tenga rango numérico completo. Se trata de una prueba de identificación local. Una iteración temporal inicializa el método de Newton para el sistema disperso. La transición interpola linealmente en cada dimensión y recorta en los extremos. La distribución estacionaria satisface las ecuaciones de balance en la misma malla. Después de calibrar se verifican todas las ecuaciones agregadas.
* Para leer un MAT, indique el nombre base sin extensión dentro de `data=Path(...)`. La inspección calcula una huella digital. La ejecución la comprueba y valida la estructura, parámetros, histograma, malla y residuos. Un estado cargado no puede redefinir los parámetros libres. Use archivos MAT de confianza de hasta 64 MiB. Primero se coloca el choque y después las variables rezagadas del hogar en el orden de su declaración.
* `stationary.household_residual` mide el máximo error absoluto de las ecuaciones tras imponer las restricciones activas. El diagnóstico escalado divide cada error entre uno más las contribuciones absolutas de las decisiones y los términos futuros en su linealización local. Al usar las decisiones originales se advierte si su error absoluto supera 1e-6. Se rechaza un estado cargado si el error escalado supera 0.01, el agregado excede 1e-7 o el de estacionariedad supera 1e-8.
* `solution.household_jacobians` combina las respuestas hacia atrás de las decisiones con los cambios hacia adelante de la distribución. Fuera del horizonte de truncamiento, las desviaciones agregadas se fijan en cero. Revise `linear_residual`, `condition_lower_bound`, `peak_response` y `warnings`. Un residuo pequeño por sí solo no garantiza estabilidad ni convergencia al ampliar el horizonte.

## Resultados de los seis ejemplos originales de la versión 7.2

Los cálculos se hicieron en Python. Las pruebas independientes comparan la matriz de respuestas con una solución analítica y verifican las desigualdades de Euler, el balance de la distribución y la interpolación en dos dimensiones. No se ha establecido igualdad numérica entre motores.

| Modelo | Malla y calibración calculadas | Error máximo del hogar, calculado / MAT / MAT refinado |
| --- | --- | --- |
| Krusell–Smith | 90 nodos, beta 0.981692 | 3.15e-14 / 2.07e-4 / 8.53e-14 |
| HANK con un activo | 90 nodos, beta 0.981659, vphi 0.787756 | 2.84e-14 / 1.29e-4 / 6.67e-14 |
| HANK con dos activos | 600 nodos, beta_ss 0.971372, chi1 4.518015, vphi 1.967205 | 2.15e-12 / 0.655 / 1.19e-12 |

El mayor residuo agregado de los tres estados calculados fue 3.1e-13. Los tres MAT generaron advertencias al usar sus decisiones originales. Al refinar el MAT de dos activos, el producto estacionario pasó de 1 a 1.000429. Tanto el estado original como el refinado superaron la comparación de horizontes.

**El programa con dos activos que calcula su propio estado estacionario es sensible al horizonte.** Con 150, 300 y 350 periodos, el producto inicial fue 0.954433, 0.958807 y 1.200574. El residuo lineal fue inferior a 2e-10 a 300 periodos. El número de condición estimado en norma 1 subió de al menos 3.77e9 a al menos 7.90e10 entre 300 y 350. Las desigualdades de Euler se cumplieron en los 99 nodos con la cota del activo líquido activa y en el nodo con la cota del activo ilíquido activa. La masa fuera de la malla fue inferior a 1e-23.

Este programa fija el saldo líquido agregado con `Bh - SUM(b)`. El programa que carga el MAT incluye en su lugar una restricción de recursos. PureMacro conserva las ecuaciones de cada archivo y marca la solución sensible como diagnóstico de horizonte finito. No se debe interpretar como una predicción convergente.

Desde el repositorio, reproduzca las seis ejecuciones originales, los tres ajustes del MAT y tres soluciones adicionales con horizonte de 350 periodos. La prueba contrasta el impacto calculado para el horizonte ampliado con una solución completa independiente a 350 periodos.

```shell
PYTHONPATH=. python tools/reference_validation/check_heterogeneity.py dynare-7.2/examples/heterogeneity --out checks.json
```

## Por qué un horizonte mayor no selecciona una trayectoria única

Un residuo pequeño indica que una trayectoria satisface las ecuaciones para un horizonte dado. Para estudiar la unicidad se pueden usar directamente las ecuaciones linealizadas en la **malla de 600 nodos** de `hank_two_assets_steady_state.mod`. La masa de la distribución de hogares suma uno, por lo que quedan 599 coordenadas independientes. Al agregar los rezagos de `i`, `w`, `K` y `p` hay 603 condiciones iniciales.

La descomposición de Schur generalizada y ordenada del sistema de dimensión 1,821 da **605 raíces estables**. Las soluciones estables abarcan las 603 condiciones iniciales. Quedan dos variaciones independientes que se desvanecen con el tiempo y dejan intactas las condiciones iniciales. Al menos una altera el producto de impacto. El mayor módulo estable es 0.990675 y el menor módulo inestable es 1.020544. El residuo máximo del subespacio estable es inferior a \(3\times10^{-11}\).

En esta malla, el ejemplo calculado presenta indeterminación local de primer orden. Seleccionar una trayectoria del producto exigiría un supuesto económico adicional. El resultado no se extiende a la especificación que carga el archivo MAT. Para repetir la prueba sin fecha terminal ejecute el siguiente comando desde el repositorio. La descomposición de la matriz densa puede tardar varios minutos.

```shell
PYTHONPATH=. python tools/reference_validation/diagnose_two_asset_hank.py dynare-7.2/examples/heterogeneity/hank_two_assets_steady_state.mod --out determinacy.json
```

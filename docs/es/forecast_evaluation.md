> 🇬🇧 [English](../forecast_evaluation.md) · 🇪🇸 Español

# Cómo cambian las revisiones la clasificación de los pronósticos

¿Qué pronóstico del PIB fue más preciso? La respuesta puede depender de la edición del PIB que se use para evaluarlo. Con `puremacro.forecast.backtest_vintages`, cada modelo genera un pronóstico por fecha de corte y período objetivo. La función evalúa ese mismo pronóstico con el primer y el último dato del archivo.

Estas funciones están disponibles en el código fuente en desarrollo. Los ejemplos se ejecutan sin conexión.

## Reconstruir un pronóstico

En este ejemplo, la primera estimación de marzo es 3.0 y una edición posterior la revisa a 2.0. La última observación coincide con la primera estimación. La media histórica coincide con el dato revisado.

```python
import pandas as pd
from puremacro.forecast import backtest_vintages

panel = pd.DataFrame([
    ("2024-01-01", "2024-02-10", 1.0),
    ("2024-02-01", "2024-03-10", 3.0),
    ("2024-03-01", "2024-04-10", 3.0),
    ("2024-03-01", "2024-05-10", 2.0),
], columns=["date", "vintage", "value"])

models = {
    "last": lambda s, target: s.iloc[-1],
    "mean": lambda s, target: s.mean(),
}
run = backtest_vintages(panel, [("2024-03-31", "2024-03-01")], models)
print(run.summary())
print(run.details[["last_date", "first_vintage", "latest_vintage", "revision"]])
assert run.summary().loc[("last", "first"), "mae"] == 0
assert run.summary().loc[("mean", "latest"), "mae"] == 0
```

El calendario contiene pares **(fecha de corte de la información, fecha de referencia del objetivo)**. El trimestre ya puede haber terminado en la fecha de corte, siempre que el dato siga sin publicarse. Usa fechas sin zona horaria o cadenas ISO como `2024-03-31`. Una fecha sin hora representa la medianoche. Una publicación que coincide exactamente con el corte ya está disponible.

- Proporciona una sola serie con pares `(date, vintage)` únicos. En `VintagePanel.df`, filtra por país, variable, proveedor, identificador de serie y unidad. Para calcular tasas de crecimiento, transforma primero los niveles **dentro de cada edición**. Véase [datos en tiempo real](real_time_data.md).
- Con `history="asof"` cada fecha de referencia conserva su último dato disponible. Con `history="edition"` se usa exclusivamente la edición más reciente. Esta segunda opción sirve para ediciones completas que cambian de base o recortan el historial.
- Cada función recibe una copia de la serie de observaciones anteriores y la fecha objetivo. El nombre de la serie es la fecha de corte. Los predictores adicionales, los datos para ajustar hiperparámetros y los parámetros estimados que aporte la función también deben respetar ese corte.
- El primer y el último dato se refieren al archivo disponible. Un archivo truncado puede omitir la publicación inicial. Para fijar el corte de evaluación, filtra el panel antes de ejecutar el ejercicio. Si el objetivo aparece en una sola edición, ambas evaluaciones usan ese dato.
- La ejecución se detiene si faltan objetivos o antecedentes, se repiten pares, el objetivo ya se conoce o falla un pronóstico. Cada pronóstico de un mismo objetivo en una fecha de corte distinta recibe el mismo peso. Separa los calendarios si quieres comparar por horizonte.

`run.details` conserva el pronóstico, las fechas de la muestra y las observaciones para cada modelo y par. El error es el dato observado menos el pronóstico, por lo que `error_latest - error_first` equivale a la revisión. `summary()` informa el número de pronósticos, el error medio, el error absoluto medio y la raíz del error cuadrático medio. Usa `run.plot(metric="rmse")` para comparar o `run.to_latex()` para generar una tabla.

## Dar a cada observación el mismo plazo de revisión

Las observaciones más antiguas han tenido más oportunidades de cambiar. Usa `revision_months` para evaluarlas a una edad común. El dato de marzo aparece el 10 de abril. Al cabo de un mes se conoce la revisión del 10 de mayo. El archivo termina ese día y aún se desconoce el valor a los dos meses.

```python
aged = backtest_vintages(
    panel, [("2024-03-31", "2024-03-01")], models, revision_months=1
)
print(aged.details[["fixed_cutoff", "fixed_vintage", "fixed", "fixed_censored"]])
assert aged.summary().loc[("mean", "fixed"), "mae"] == 0

pending = backtest_vintages(
    panel, [("2024-03-31", "2024-03-01")], models, revision_months=2
)
assert pending.details["fixed_censored"].all()
assert pending.summary()["n_obs"].eq(0).all()
```

Cuenta meses naturales desde la **primera edición observada** de cada dato. Un cierre de mes pasa al cierre del mes de destino. En los demás casos se conserva el día, si existe, o se usa el último día, a la misma hora. `fixed_cutoff` indica el vencimiento del plazo y `fixed_vintage` la última observación disponible hasta esa fecha inclusive. Con cero meses se recupera la primera edición.

Se supone que cada dato sigue vigente hasta su actualización. Verifica primero la integridad del archivo. Si solo se registran cambios y has comprobado la cobertura hasta una fecha posterior a la última actualización, declárala con `archive_end`. Por defecto se usa la última edición del panel. Hay censura por la derecha cuando el plazo vence después. `details` conserva todos los pronósticos. Las tres evaluaciones de `summary()` usan los mismos casos elegibles e indican `n_obs`, `n_total` y `n_censored`. Sin casos elegibles las métricas quedan sin valor.

## Evaluar la distribución predictiva

Un intervalo muy amplio puede cubrir todas las observaciones. La puntuación del intervalo también penaliza su amplitud. Para un intervalo central del 80%, cada unidad que separa un dato exterior del límite más cercano suma 10 unidades. En el tercer trimestre del ejemplo, la amplitud de 2 y la distancia de 1 dan una puntuación de 12.

```python
from puremacro.forecast import interval_score, pinball_loss, score_quantiles

y = pd.Series([1., 3., 5.], index=["Q1", "Q2", "Q3"])
q = pd.DataFrame({.1: [0., 1., 2.], .5: [1., 2., 3.], .9: [2., 3., 4.]}, index=y.index)
scores = score_quantiles(y, q)
print(scores.summary())
print(scores.wis)
print(pinball_loss(y, q[.1], tau=.1))
print(interval_score(y, q[.1], q[.9], alpha=.2))
assert scores.calibration.loc[.8, "coverage"] == 2 / 3
fig = scores.plot()
```

Usa **cuantiles predictivos**. Por ejemplo, `puremacro.gar.qar` los devuelve en `q_pred`. Las columnas `lo` y `hi` miden la incertidumbre sobre la estimación de cada cuantil.

`score_quantiles` requiere el mismo índice de filas sin duplicados, la mediana y pares simétricos de probabilidades numéricas. Rechaza los cruces de cuantiles. `pinball_loss` también permite evaluar una sola cola. `calibration` muestra las proporciones de observaciones dentro, por debajo y por encima del intervalo, la amplitud media y la puntuación media. Ambos extremos cuentan como cubiertos.

La puntuación ponderada de intervalos (WIS) asigna un peso de ½ al error absoluto de la mediana y de α/2 a cada puntuación de intervalo, donde α es uno menos la cobertura nominal. La suma se divide entre el número de intervalos más ½. Una puntuación menor es mejor. Usa las mismas probabilidades y fechas de observación al comparar modelos. Las pruebas reproducen el [ejemplo corregido de Bracher et al.](https://doi.org/10.1371/journal.pcbi.1010592) y verifican la [fórmula equivalente de pérdida por cuantiles](https://doi.org/10.1371/journal.pcbi.1008618).

Para evaluar distribuciones con datos en tiempo real, **todos** los modelos deben devolver una serie con los mismos niveles de probabilidad. Las métricas puntuales usan la mediana. Si hay varios modelos, selecciona el mismo modelo en ambas tablas antes de evaluar su calibración.

```python
def empirical(s, target):
    return s.quantile([.1, .5, .9])

dist = backtest_vintages(panel, [("2024-03-31", "2024-03-01")], {"history": empirical})
print(dist.summary())
print(score_quantiles(dist.details["latest"], dist.quantiles).calibration)
```

Para simulaciones, `puremacro.forecast.crps_ensemble` usa el denominador *M(M−1)* en el término de pares y `puremacro.nowcast.crps_ensemble` evalúa la distribución empírica con *M²*. Con una simulación, ambos devuelven el error absoluto. Al ordenar cada fila, la memoria de trabajo crece linealmente con el número de simulaciones. Proporciona una observación por fila y una matriz de simulaciones no vacía.

## PIB real de América del Norte, 2010T1–2025T4

El modelo de **cambios** obtuvo un WIS medio menor en los tres países con la primera edición disponible de la OCDE. Con la edición de agosto de 2026 ganó el **crecimiento histórico** en México y Estados Unidos. En conjunto, la diferencia fue de apenas 0.012 puntos porcentuales. **Al excluir los objetivos de 2020 y 2021 desaparece la inversión del orden en el conjunto.** Se mantienen los pronósticos y los historiales que se usaron para calcularlos.

![La diferencia en el WIS medio cambia de signo en México, Estados Unidos y el conjunto de países.](../assets/gdp_vintages.es.svg)

Un punto a la izquierda de cero favorece al modelo de cambios. La tabla presenta el WIS medio en puntos porcentuales con el mismo peso por país y trimestre.

| Objetivos | Edición de evaluación | Casos por modelo | Crecimiento histórico | Cambios |
|---|---|---:|---:|---:|
| Todos | Primera disponible | 192 | 1.2460 | 1.1765 |
| Todos | Agosto de 2026 | 192 | 1.2941 | 1.3064 |
| Sin 2020–2021 | Primera disponible | 168 | 0.5927 | 0.4497 |
| Sin 2020–2021 | Agosto de 2026 | 168 | 0.6730 | 0.5475 |

Al cierre de cada trimestre tomamos la última edición mensual de la OCDE (STES) y calculamos el crecimiento interanual del PIB real como `100 * (PIB_t / PIB_{t-4} - 1)`. El modelo de **crecimiento histórico** usa las últimas 40 tasas de crecimiento. El de **cambios** suma a la última tasa conocida cada uno de los últimos 40 cambios observados a *h* trimestres. La distancia *h* al objetivo fue de dos trimestres en cuatro casos y de uno en los 188 restantes. Ambos modelos usan los percentiles 5, 25, 50, 75 y 95 con interpolación lineal.

El mes de edición de la OCDE identifica la captura de datos. Este ejercicio no permite determinar el día de publicación nacional. Las últimas estimaciones aún pueden cambiar. Las tasas de crecimiento comparten trimestres y los países comparten choques, por lo que la comparación es descriptiva.

Desde la raíz del repositorio puedes reproducir el estudio, exportar los 384 pronósticos, regenerar ambas figuras y verificar cada fila mediante un cálculo independiente a partir de los niveles.

```sh
python -m tools.reference_validation.gdp_vintages
python -m tools.reference_validation.gdp_vintages --details > forecasts.csv
python -m tools.reference_validation.gdp_vintages --figures docs/assets
python -m pytest -q tests/test_forecast/test_gdp_vintages.py
```

La fuente congelada es `curso/data_curso/oecd_stes_vintages_gdp.csv.gz` (revisiones STES de la OCDE, PIB real). Antes de leerla, el programa verifica la huella SHA-256 `a95f91ada347f7e71e051a1fd047ecd43576b342007dfa0630e37841ba2bb707`.

## ¿Se sostiene el cambio de clasificación del PIB al comparar los mismos casos?

A los 12 meses se pueden evaluar **185 de 192** observaciones país-trimestre. Quedan pendientes tres en México y dos en cada uno de los otros países. En esos 185 casos, el WIS medio de cambios frente al de crecimiento histórico es 1.2001 frente a 1.2720 en la primera edición, 1.2425 frente a 1.2707 a los 12 meses y 1.3351 frente a 1.3219 en agosto de 2026.

Para la [inferencia pareada](forecast_rankings.md) usamos los 61 trimestres consecutivos hasta 2025T1 en los que están presentes los tres países. Quedan fuera dos observaciones elegibles de 2025T2. Se remuestrean bloques de trimestres enteros en conjunto para países y modelos. La última fila calcula el cambio del WIS entre ediciones para cada modelo antes de comparar los dos cambios.

| Cambios menos crecimiento histórico, puntos de WIS | Media en 183 casos | Bloques de 4 trimestres | Bloques de 8 trimestres |
|---|---:|---:|---:|
| Primera edición observada | −0.0716 | [−0.3963, 0.2532] | [−0.3539, 0.2108] |
| 12 meses | −0.0274 | [−0.3801, 0.3253] | [−0.3347, 0.2798] |
| Agosto de 2026 | 0.0145 | [−0.3019, 0.3309] | [−0.2757, 0.3047] |
| Agosto de 2026 menos primera edición | 0.0861 | [−0.0632, 0.2353] | [−0.0501, 0.2222] |

**Los datos dejan abierta la dirección del cambio.** Cada fila se evalúa por separado con un nivel nominal del 95%, 9999 remuestreos y semilla 20261213. Usamos cuatro trimestres como longitud principal y ocho para evaluar la sensibilidad. Los intervalos suponen estabilidad en las diferencias de pérdida, un supuesto exigente durante la pandemia. La cobertura conjunta entre filas no está garantizada. El análisis que excluye la pandemia sigue siendo descriptivo para evitar unir trimestres separados por dos años.

La tabla usa los errores estándar originales en todas las réplicas. Como comprobación exploratoria, al reestimarlos en cada réplica el intervalo de cuatro trimestres para el cambio se amplía a [−0.1903, 0.3624]. El resultado sigue sin ser concluyente.

## ¿Qué cobertura se obtiene en paneles cortos?

Simulamos 500 paneles independientes por longitud de la serie. Los errores de cada modelo son sumas móviles de cuatro innovaciones gaussianas divididas por dos. Cada innovación combina un choque común a tres países (carga 0.8) y otro específico del país (0.6), independientes entre sí y entre modelos. Al multiplicar los errores del tercer modelo por 1.15 se obtienen pérdidas cuadráticas esperadas de 1, 1 y 1.3225. Las posiciones verdaderas son 1, 1 y 3. Usamos 999 remuestreos por panel y longitud de bloque, con los mismos paneles para los tres tamaños de bloque.

La tabla usa los errores estándar fijos de la opción predeterminada.

| Trimestres | Bloque | Cobertura de todas las diferencias (error estándar de Monte Carlo en pp) | Cobertura de todas las posiciones | Posiciones admitidas por modelo en promedio |
|---:|---:|---:|---:|---:|
| 64 | 1 | 63.0% (2.2) | 84.4% | 2.44 |
| 64 | 4 | 87.4% (1.5) | 96.0% | 2.73 |
| 64 | 8 | 83.8% (1.6) | 95.0% | 2.71 |
| 256 | 1 | 65.6% (2.1) | 82.6% | 2.02 |
| 256 | 4 | 88.0% (1.5) | 95.0% | 2.46 |
| 256 | 8 | 90.0% (1.3) | 96.0% | 2.53 |

**La cobertura conjunta de las diferencias queda por debajo del 95% en todos los diseños.** Incluso cuando la cobertura de la clasificación se acerca al nivel nominal, los intervalos suelen admitir casi las tres posiciones. Más remuestreos reducen el ruido de simulación del cuantil bootstrap. La información temporal sigue limitada por la muestra. Estos resultados se refieren al diseño simulado.

En una **comparación exploratoria con los mismos paneles**, `studentization="resample"` arroja coberturas conjuntas de 69.0%, 97.8% y 97.0% con 64 trimestres y bloques de 1, 4 y 8, respectivamente. Con 256 trimestres se obtienen 66.6%, 94.4% y 95.6%. Con 64 trimestres y bloques de cuatro, la amplitud media del intervalo aumenta de 1.305 a 1.780 unidades de error cuadrático. En promedio se admiten 2.93 de las tres posiciones. Se pierde precisión y estos resultados no establecen qué método conviene fuera de este diseño.

```sh
python -m tools.reference_validation.gdp_vintages --revision-months 12
python -m tools.reference_validation.gdp_vintages --revision-months 12 --details > aged.csv
python -m tools.reference_validation.gdp_vintages --revision-months 12 --rankings
python -m tools.reference_validation.gdp_vintages --revision-months 12 --rankings --studentization resample
python -m tools.reference_validation.validate_forecast_rankings
python -m tools.reference_validation.validate_forecast_rankings --studentization resample
```

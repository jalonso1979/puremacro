> 🇬🇧 [English](../forecast_rankings.md) · 🇪🇸 Español

# ¿Cuánta incertidumbre hay en el orden de los pronósticos?

Un modelo puede tener la menor pérdida media y aun así competir por el primer puesto con otro muy parecido. `puremacro.forecast.forecast_rankings` compara todos los pares de modelos de forma simultánea e indica qué posiciones son compatibles con los resultados.

## Una comparación trimestral

El ejemplo simula errores absolutos para tres pronósticos en dos países. Para cada país y fecha, los modelos comparten una perturbación. La muestra contiene **64 trimestres** con observaciones de ambos países en cada trimestre.

```python
import numpy as np
import pandas as pd
from puremacro.forecast import forecast_rankings

rng = np.random.default_rng(830)
idx = pd.MultiIndex.from_product(
    [pd.period_range("2010Q1", periods=64, freq="Q"), ["CA", "US"]],
    names=["target", "country"],
)
error = rng.normal(size=len(idx))
losses = pd.DataFrame({
    "mean": np.abs(error),
    "AR": np.abs(error + rng.normal(scale=.1, size=len(idx))),
    "drift": np.abs(error + .9),
}, index=idx)
result = forecast_rankings(losses, block_length=4, seed=17)
print(result.summary())
print(result.pairwise)
assert result.ranks["rank_high"].tolist() == [2, 2, 3]
fig = result.plot()
```

La pérdida media muestral de `mean` es 0.716 y la de `AR` es 0.727. El intervalo simultáneo del 95 % para la diferencia va de −0.025 a 0.003. **Cualquiera de los dos podría ocupar el primer lugar.** Según estos intervalos, ambos tienen una pérdida esperada menor que `drift`. El ejemplo usa errores simulados y no estima modelos.

## Cómo elegir la comparación

- Usa una columna por modelo, con nombres de texto distintos. Proporciona pérdidas finitas para los mismos objetivos, horizonte, edición de evaluación y función de pérdida. Un valor menor es mejor. Se admiten valores negativos.
- Usa un índice temporal o uno de dos niveles en el orden `(tiempo, país)`. La función ordena las fechas. Cada período debe contener exactamente una observación de cada país. Usa enteros consecutivos, un DatetimeIndex regular o un PeriodIndex. Si importa detectar trimestres faltantes, conviene un PeriodIndex trimestral. Una secuencia regular de fechas puede ocultar omisiones sistemáticas.
- El parámetro de interés es la pérdida esperada con igual ponderación entre los países elegidos. Todos los períodos pesan lo mismo. La inferencia mantiene fijos los países. Para estudiar las revisiones, calcula para cada modelo la pérdida con la última edición menos la pérdida con la primera, emparejando por objetivo y país. Una diferencia negativa indica que la revisión favoreció a A frente a B. Este contraste mide el cambio en su desempeño relativo.
- `result.ranks` recoge las pérdidas medias, las posiciones muestrales y los límites simultáneos. Los modelos empatados comparten la mejor posición del empate. El cálculo usa las diferencias emparejadas antes de redondear, por lo que dos medias impresas pueden parecer idénticas. Para exportar la tabla usa `to_frame()`, `to_markdown()`, `to_latex()` o `to_typst()`.

## Cómo se construyen los intervalos

Para cada par A, B se calcula la pérdida de A menos la de B y se promedia entre países y fechas. Un valor negativo favorece a A. Cada réplica bootstrap selecciona bloques de fechas consecutivas cuyos inicios siguen una distribución uniforme e independiente. Al llegar al final, el bloque continúa desde la primera fecha. El último bloque se recorta hasta completar el tamaño de la muestra original. Todos los países y modelos siguen la misma selección, lo que conserva su dependencia contemporánea.

El error estándar es la **desviación estándar condicional exacta de la media del bootstrap circular**. Escribimos el número de fechas como $T=qL+r$, donde $L$ es la longitud del bloque. Para cada inicio posible, $S_k$ suma las diferencias medias entre los países durante $k$ períodos a partir de esa fecha. La independencia de los inicios de los bloques implica

$$
s^2 = \frac{q\,\mathrm{Var}(S_L)+\mathrm{Var}(S_r)}{T^2}.
$$

Ambas varianzas ponderan por igual los $T$ inicios posibles y $S_0=0$. Este cálculo elimina el ruido de simulación del error estándar. El valor crítico sí se obtiene por simulación.

En cada réplica se calcula, para cada par estimable, la desviación absoluta de la media simulada respecto de la original dividida por el error estándar fijo $s$ del par. Se toma el máximo entre pares. Con $B$ réplicas se ordenan estos máximos de menor a mayor y se usa el de posición $\lceil (B+1)(1-\alpha)\rceil$, contando desde uno. Para construir los intervalos simultáneos se suma y se resta a cada diferencia el valor crítico multiplicado por su error estándar. El valor p ajustado cuenta los máximos que igualan o superan la diferencia estandarizada absoluta observada, suma uno y divide entre $B+1$. Los empates numéricos se cuentan en la cola superior.

Cuando todo el intervalo es negativo, A supera a B. El límite inferior de la posición de un modelo es uno más el número de competidores que lo superan según los intervalos. El superior es el número de modelos menos el de competidores a los que supera. Si los intervalos cubren conjuntamente las diferencias verdaderas, estos límites incluyen todas las posiciones verdaderas. Una diferencia constante o periódica con varianza nula de los bloques puede impedir la inferencia. Los pares cuya escala sea nula o numéricamente indistinguible de cero llevan `estimable=False`, intervalos no acotados y valores p ajustados ausentes. No imponen ningún orden.

## Recalcular la incertidumbre en cada réplica

Por defecto, `studentization="fixed"` usa el mismo error estándar en todas las réplicas bootstrap. Con `studentization="resample"` se vuelve a estimar el denominador de cada diferencia estandarizada sobre la serie concatenada de cada réplica, con la misma fórmula circular y longitud de bloque. El estadístico observado y los extremos de los intervalos usan el error estándar original. Cambian el valor crítico y los valores p ajustados.

```python
alternative = forecast_rankings(losses, block_length=4, seed=17, studentization="resample")
np.testing.assert_allclose(alternative.pairwise.std_error, result.pairwise.std_error)
print(alternative.critical_value, alternative.n_degenerate_draws)
```

Si en una réplica el error estándar de algún par originalmente estimable es numéricamente cero, el máximo de esa réplica es infinito. `n_degenerate_draws` cuenta esas réplicas. Si el valor crítico es infinito, todos los intervalos quedan sin acotar. Esta opción requiere más cálculo y puede producir intervalos muy amplios cuando predominan unas pocas observaciones extremas. Elige el método antes de examinar la clasificación.

## Límites

Con `alpha=0.05` se busca controlar aproximadamente la probabilidad de cometer algún error entre todas las comparaciones de **una llamada**. Distintos horizontes, ediciones y longitudes de bloque forman familias distintas. El bootstrap requiere diferencias estacionarias con dependencia débil y suficientes períodos. **En series cortas y con errores persistentes, la cobertura puede quedar por debajo del nivel nominal.** Véanse el [ejemplo del PIB y el experimento de cobertura](forecast_evaluation.md).

Elige `block_length` entre 1 y $T-1$ períodos. Con un período se trata cada fecha como independiente. Considera el solapamiento de horizontes y la persistencia, comprueba que quepan muchos bloques y comunica la sensibilidad a longitudes plausibles. Por defecto se generan 1,999 réplicas con semilla 0. Aumentar las réplicas mejora la precisión del cuantil simulado, pero no añade observaciones. Para seleccionar un conjunto de modelos mediante eliminación secuencial, véase `puremacro.forecast.model_confidence_set`.

El método combina el [remuestreo circular de Politis y Romano](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data) con la [proyección de diferencias simultáneas sobre posiciones de Mogstad y coautores](https://home.uchicago.edu/~amshaikh/webfiles/rankingsconf.pdf).

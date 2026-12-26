> 🇬🇧 [English](../dynare_comparison.md) · 🇪🇸 Español

# ¿Qué sorprendió al modelo de Smets y Wouters en 1980?

[Descargar el cuaderno](tutorials/dynare_comparison.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

¿Qué trimestre fue más difícil de pronosticar para siete series de Estados
Unidos en conjunto? ¿Qué parte de la tasa de fondos federales de ese trimestre
atribuye el modelo a los choques de política monetaria? Usa dos conjuntos de
datos históricos y compara los resultados con Dynare trimestre a trimestre.

Instala la versión de desarrollo con `python -m pip install -e . matplotlib`
desde la raíz del repositorio. Ejecuta las celdas en orden. PureMacro incluye
los datos y las referencias. Estas celdas funcionan sin conexión a internet
y sin instalar Dynare.

## 1. Localiza la menor densidad predictiva conjunta

Usa el modelo lineal de 40 ecuaciones de [Smets y Wouters (2007)](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586).
Fija los 36 parámetros estimados, incluidas las desviaciones estándar de los
choques, en la moda posterior archivada por los autores. Cambia únicamente los
datos históricos. Cada muestra abarca 156 trimestres entre 1966Q1 y 2004Q4.

```python
from puremacro.dsge import benchmark_sw07

authors = benchmark_sw07()
fred = benchmark_sw07("fred")
for run in (authors, fred):
    print(run.summary())
    assert run.passed
print(authors.log_scores.nsmallest(4))
```

Para cada fecha \(t\), el filtro de Kalman pronostica las siete variables
con las filas disponibles hasta \(t-1\). El primer pronóstico es el estado
estacionario bajo una distribución inicial estacionaria. El logaritmo de la
densidad predictiva \(\log p(y_t \mid y_{1:t-1},\theta)\) incluye la constante
gaussiana y toma en cuenta la covarianza de los errores de pronóstico.
Un error grande en una serie volátil puede ser poco sorprendente.

| Datos | Suma de logaritmos de densidad | Trimestre con menor densidad |
| --- | ---: | --- |
| Réplica de los autores | −822.747809 | 1980Q4 |
| Reconstrucción con FRED | −807.476646 | 1980Q4 |

Son **diagnósticos dentro de la muestra**. Los parámetros se estimaron con
la muestra completa y los datos pueden incluir revisiones. Ninguna de las
sumas es la verosimilitud marginal del cuadro 2. Cada suma evalúa observaciones
distintas, por lo que la diferencia no permite ordenar modelos ni aislar el
efecto de las revisiones.

## 2. Interpreta el error de pronóstico a un trimestre

```python
import pandas as pd
import matplotlib.pyplot as plt

quarter = authors.log_scores.idxmin()
assert quarter == fred.log_scores.idxmin() == "1980Q4"
rates = pd.DataFrame({
    "ffr": authors.observations["ffr"],
    "forecast": authors.forecasts["ffr"],
})
window = rates.loc["1978Q1":"1983Q4"]
fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
ax.plot(window.index, window["ffr"], "o-", label="ffr", color="#164f66")
ax.plot(window.index, window["forecast"], "--", label="forecast", color="#b05519")
ax.axvline(quarter, color="0.4", linewidth=1)
ax.set_xticks(window.index[::4])
ax.set_ylabel("% / Q")
ax.legend()
plt.show()
print(rates.loc[quarter])
print(authors.forecast_errors.loc[quarter])
F = authors.forecast_covariance.loc[quarter]
print(F.at["ffr", "ffr"] ** 0.5)
print(authors.standardized_errors.loc[quarter])
```

La tasa de fondos federales de los autores fue 3.9633 en **porcentaje trimestral**.
El modelo pronosticó 2.5162, con un error de +1.4472 puntos porcentuales.
Las siete series determinaron la fecha elegida. Por sí sola, la sorpresa en
la tasa no permite atribuir el movimiento a la política monetaria.

La desviación estándar predictiva de la tasa para ese trimestre era de 0.2366
puntos. El error equivale a **6.12 desviaciones estándar**. La primera matriz,
de 1966Q1, da una desviación estándar incondicional de 0.6213. Las matrices
posteriores incorporan las observaciones previas. Con parámetros fijos,
datos completos y un modelo lineal gaussiano, ambas muestras comparten las
covarianzas. Los errores dependen de los datos. La densidad conjunta incluye
las covarianzas cruzadas que se pierden al examinar cada serie por separado.

## 3. Descompón el nivel de la tasa

El suavizador usa los 156 trimestres para inferir los choques. Cada entrada de
`smoothed_shocks` es una innovación estimada para ese trimestre. Cada entrada
de `components["ffr"]` mide cómo incide en el nivel de la tasa la historia de
ese choque hasta ese trimestre, incluidos sus efectos a través de otras
ecuaciones. Los choques son estimaciones del modelo. Solo las series
macroeconómicas son observadas.

```python
import numpy as np

parts = pd.DataFrame({
    run.dataset: run.components["ffr"].loc[quarter]
    for run in (authors, fred)
})
print(parts.round(4))
for run in (authors, fred):
    table = run.components["ffr"]
    total = table.drop(columns=["actual", "residual"]).sum(axis=1)
    np.testing.assert_allclose(total, run.observations["ffr"], rtol=0, atol=1e-8)
    print(run.dataset, "em", run.smoothed_shocks.at[quarter, "em"],
          "ffr / em", table.at[quarter, "em"])
```

El modelo atribuye +0.5847 puntos a la política monetaria (`em`) con los datos
de los autores y +0.5839 con FRED. El margen salarial (`ew`) aporta +0.8774
y +0.7826 respectivamente. Las otras columnas corresponden a productividad
(`ea`), prima de riesgo (`eb`), gasto (`eg`), tecnología específica de la
inversión (`eqs`) y margen de precios (`epinf`). Suma el estado heredado y
el estado estacionario para recuperar la tasa observada. Esta descomposición
depende de los supuestos de identificación del modelo. Por sí sola no
establece una explicación causal.

**Prueba con otra variable.** Sustituye `"ffr"` por `"infl"` en la última
celda. ¿Tiene el mismo signo la contribución de la política monetaria?
¿Cómo cambia la respuesta en 1974Q4?

## Datos y verificación independiente

- `authors` utiliza `usmodel_data.mat` y `usmodel_mode.mat` de los archivos
  de réplica de la AER distribuidos en [DSGE_mod](https://github.com/JohannesPfeifer/DSGE_mod/tree/master/Smets_Wouters_2007) de Johannes Pfeifer.
  El crecimiento y la inflación se expresan como diferencias logarítmicas
  trimestrales multiplicadas por 100. Las horas conservan el nivel de los
  autores. La tasa de fondos federales se expresa en porcentaje trimestral.
- `fred` usa la reconstrucción con [FRED](https://fred.stlouisfed.org/)
  del 30 de septiembre de 2026, basada en el [apéndice de datos](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp722.pdf).
  Divide el PIB real (`GDPC1`), el consumo y la inversión fija deflactados
  (`PCEC`, `FPI`) entre `CNP16OV`. Deflacta esos gastos y el salario nominal
  (`COMPNFB`) con `GDPDEF`, que también sirve para calcular la inflación.
  Resta la media muestral a 100 veces el logaritmo de las horas
  (`PRS85006023` por `CE16OV` entre `CNP16OV`). Promedia las series mensuales
  de cada trimestre y divide `FEDFUNDS` entre cuatro.

PureMacro usa su representación de espacio de estados para los pronósticos
y el solucionador general de archivos `.mod` para la descomposición histórica.
La referencia independiente se obtuvo con Dynare 7.2 y Octave 11.3.0, a
primer orden, con `lik_init=1`, sin premuestra y con varianza de medición
nula. La descomposición usa una regularización numérica de \(10^{-15}\).
`calib_smoother` de Dynare proporciona pronósticos, covarianzas y choques
suavizados. El exportador alinea los pronósticos por fecha de destino y
calcula las densidades logarítmicas en Octave. `shock_decomposition` proporciona
ocho contribuciones por serie y fecha, incluido el estado heredado. Para cada
muestra, `checks` compara 18,720 entradas con tolerancia absoluta de \(10^{-8}\)
y verifica por separado 1,092 observaciones reconstruidas. Consulta las huellas
digitales de los datos y el programa en `run.metadata`.

Para reconstruir las referencias, indica la carpeta que contiene `dynare.m`
y elige una carpeta de salida nueva. El comando requiere `octave-cli` y
conserva el modelo generado, los datos, las exportaciones y los registros
de cada ejecución.

```bash
python tools/reference_validation/export_sw07_observed.py sw07-review --dynare /path/to/dynare/matlab
```

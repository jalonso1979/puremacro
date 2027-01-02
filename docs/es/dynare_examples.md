> 🇬🇧 [English](../dynare_examples.md) · 🇪🇸 Español

# Ejecute archivos originales de Dynare

[Descargar el cuaderno](tutorials/dynare_examples.ipynb) · [Guía de migración](dynare_migration.md)

**PureMacro 7.5.0.** Instale la biblioteca en un entorno local de Python. Descargue y descomprima el [código de Dynare 7.2](https://www.dynare.org/release/source/dynare-7.2.tar.xz) junto al cuaderno. Estos ejemplos leen los archivos originales. Para resolverlos en PureMacro basta con Python.

## ¿Qué pide el archivo?

Dos archivos con las mismas ecuaciones pueden plantear preguntas distintas. Uno puede pedir una respuesta de política y el otro, una muestra artificial para estimar el modelo. Inspeccione primero las instrucciones activas del preprocesador y los datos requeridos.

```python
from pathlib import Path
import numpy as np
import puremacro as pm

examples = Path("dynare-7.2/examples")
source = examples / "estimation" / "schorfheide_2000.mod"
check = pm.dynare.inspect(source)
assert "DATA_REQUIRED" in check.compatibility()["findings"]
ready = pm.dynare.inspect(source, data=source.parent)
assert ready.exit_code == 0, ready.suggestions()
print(ready.declarations, ready.source_hashes.keys())
```

La primera inspección solicita acceso a los datos. La segunda lee un cuadro histórico de `schorfheide_2000_data.m`. PureMacro admite una matriz numérica finita, selección de columnas, multiplicación por un escalar, cocientes elemento a elemento y las funciones `diff` y `log`. Examina el archivo completo y rechaza cualquier otra instrucción. Un DataFrame proporcionado por el usuario tiene prioridad. Mantenga juntos los archivos y autorice la carpeta más pequeña que los contenga.

La [réplica de Schorfheide](https://doi.org/10.15456/jae.2022314.0708799949) parte de 193 observaciones trimestrales en niveles. Las diferencias de los logaritmos del deflactor y del PIB real por habitante producen 192 observaciones, de 1950T1 a 1997T4. El lector no deduce las fechas de los comentarios. Ejecute `pm.dynare(source, data=source.parent).estimation` para obtener la estimación solicitada, incluidas las 20,000 extracciones de la distribución posterior. Puede tardar varios minutos. Una densidad beta diverge en la frontera de su soporte. El óptimo es local y se omite la evidencia de Laplace. Revise las cadenas antes de citar los resultados.

## ¿Cómo evito generar observaciones?

El siguiente ejercicio conserva en el resultado la solicitud de 500 periodos y calcula momentos analíticos y ocho fechas de respuesta al impulso.

La trayectoria teórica es \(x_h=0.02(0.7)^h\), condicionada a un solo choque en \(h=0\).

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory() as scratch:
    path = Path(scratch) / "prices.mod"
    path.write_text("""
    var x;
    varexo u;
    model(linear);
      x = 0.7*x(-1) + u;
    end;
    shocks;
      var u; stderr 0.02;
    end;
    stoch_simul(order=1, irf=8, periods=500) x;
    """)
    theory = pm.dynare.theoretical(path)
    print(theory.route, theory.omissions)
    np.testing.assert_allclose(theory.irfs["x_u"], 0.02 * 0.7**np.arange(8))
    assert theory.requested_periods == 500
```

La misma función permite estudiar el archivo original de Galí. Las instrucciones posteriores guardarían una muestra artificial, estimarían el modelo con ella y crearían gráficas mediante funciones externas. PureMacro indica qué parte omitió. El modelo tiene una raíz unitaria nominal. Una respuesta finita a un choque monetario no implica que el nivel de precios sea estacionario.

```python
gali = pm.dynare.theoretical(examples / "estimation" / "gali_2015.mod")
print(gali.omissions)
print(gali.irfs["yhat_eps_nu"].head())
assert len(gali.irfs["yhat_eps_nu"]) == 40
```

`pm.dynare(path)` intenta ejecutar el programa en orden. `pm.dynare.theoretical(path)` solicita explícitamente un estudio parcial. Para un programa ordinario con `stoch_simul` aplica el orden declarado con una calibración fija (primer orden para `model(linear)`), respeta la lista de variables y calcula 40 fechas de respuesta si el horizonte solicitado es cero. En la terminal use `puremacro-dynare execute model.mod --theoretical --outdir results`. Revise `command_summary.json` antes de utilizar los archivos CSV.

## ¿Qué tan bien describe la calibración al producto observado?

En Galí, `yhat` mide la desviación respecto del estado estacionario. Como aproximación ilustrativa, reste una tendencia lineal al logaritmo del PIB real de Estados Unidos (la serie GDPC1 de FRED incluida en la biblioteca). La elección de tendencia afecta el resultado. Al estimarla con toda la muestra, este ejercicio no permite evaluar pronósticos en tiempo real.

```python
from puremacro.datasets import load_macro_quarterly

gdp = np.log(load_macro_quarterly().real_gdp.loc["1985Q1":"2019Q4"])
t = np.arange(len(gdp))
gap = (gdp - np.polyval(np.polyfit(t, gdp, 1), t)).to_frame("yhat")
score = pm.dynare.observed(examples / "estimation/gali_2015.mod", data=gap)
assert len(score.contributions) == len(gap) == 140
assert score.excluded_states == 1
print(score.sample_covariance, score.model_covariance)
print(score.loglik, score.innovations.abs().nlargest(3, "yhat"))
```

La desviación estándar de la serie es de alrededor de 3.89% en unidades logarítmicas. El modelo calibrado implica apenas 0.30%. Solo la innovación de política monetaria tiene varianza positiva en el archivo. Antes de estimar conviene revisar la ecuación de medición, los choques activos y la muestra. Este ejercicio no estima parámetros estructurales.

Proporcione una columna por variable endógena observada, en las unidades del modelo y con fechas equidistantes. La log-verosimilitud gaussiana de primer orden usa todas las filas y conserva la calibración. `periods` y `drop` se refieren a las observaciones generadas y no recortan los datos. Solo se elimina un estado no estacionario cuando no afecta ninguna medición. En este ejemplo la función rechaza el nivel de precios como observable. También rechaza una covarianza de pronóstico singular. En la terminal ejecute `puremacro-dynare execute model.mod --observed --data observations.csv --outdir results` con las fechas en la primera columna. Revise las contribuciones de cada fecha en `loglik.csv`. Este cálculo omite las restricciones a priori y las instrucciones posteriores de estimación de Galí.

**Compruebe la log-verosimilitud por otra vía.** Solo está activo el choque monetario. La desviación del producto sigue un AR(1) con persistencia de 0.5. El archivo `tools/reference_validation/check_dynare_observed.py` obtiene la varianza de la innovación a partir de la curva de Phillips, la ecuación IS y la regla de política. Comprueba cada contribución trimestral y los datos originales del PIB. Desde el repositorio ejecute `PYTHONPATH=. python tools/reference_validation/check_dynare_observed.py dynare-7.2/examples --out observed.json`.

### ¿Qué datos utilizaría cada orden de estimación?

El programa de Galí guarda una muestra con el nombre `sim_data`. La línea 163 solicita una observación y la 175 solicita cien. Para contrastar ambas ventanas con datos observados, asocie ese nombre a la serie de PIB anterior. La serie ya está expresada en las unidades del modelo. El texto que describe las unidades sirve para documentarlas.

```python
bound = pm.dynare.bind("sim_data", gap, units={"yhat": "log GDP minus linear trend"})
program = examples / "estimation/gali_2015.mod"
study = pm.dynare.observed_windows(
    program, data=bound, system_priors={"kappa": (.03, .02)}
)
print(study.windows[["line", "first", "last", "scored", "loglik"]])
print(study.restrictions, study.binding, study.omissions)
assert study.windows.nobs.tolist() == [1, 100]
for scores, count in zip(study.contributions, (1, 100)):
    np.testing.assert_allclose(scores, score.contributions.iloc[:count])
assert np.isclose(study.restrictions.loc["kappa", "value"], .1716666666666667)
```

La primera ventana termina en 1985Q1 y la segunda en 2009Q4. Comparten la primera observación. No sume las dos log-verosimilitudes. El filtro comienza en la distribución estacionaria de las variables observadas en cada ventana. `first_obs` y `nobs` cuentan filas desde uno. `presample` condiciona el filtro y se excluye de la suma. Una opción de muestra conserva su último valor explícito. Cada orden debe declarar el mismo `datafile`.

La pendiente de la curva de Phillips, `#kappa`, combina varios parámetros. El valor de `log_density` es aproximadamente −22.094 para la distribución normal de media 0.03 y desviación estándar 0.02. Es una contribución separada de la restricción sobre la pendiente. El ejercicio conserva la calibración, omite la inicialización difusa y los programas auxiliares, y no estima una distribución posterior. El método se detiene ante cambios de calibración o instrucciones intermedias que no puede interpretar.

Para usar la terminal, guarde `gap.to_csv('gap.csv')` con las fechas trimestrales en la primera columna. Consulte `windows.csv`, `loglik.csv`, `system_priors.csv` y `command_summary.json`.

```bash
puremacro-dynare execute dynare-7.2/examples/estimation/gali_2015.mod \
  --observed-windows sim_data --data gap.csv --units "yhat=log GDP minus linear trend" \
  --system-prior kappa=.03,.02 --outdir windows
```

## ¿Qué cambia en segundo orden?

```python
file = examples / "stochastic_simulations/collard_2001_simulated_moments.mod"
second = pm.dynare.theoretical(file)
first = pm.dynare.theoretical(file, order=1)
assert second.requested_periods == 2000 and second.order == 2
assert second.requested_order == first.requested_order == 2
assert first.order == 1
print(second.moments.moments.loc[["y", "c", "k"]])
print(second.irfs["y_e"].iloc[0], first.irfs["y_e"].iloc[0])
```

El ejemplo de Collard usa segundo orden de manera predeterminada. La media analítica incluye la corrección por riesgo. Sin `pruning`, la covarianza corresponde a la regla de primer orden. La respuesta usa la regla con poda y resta la trayectoria sin choques de la trayectoria con una innovación. Es una comparación determinista. Los momentos no usan las 2,000 fechas artificiales ni los 200 periodos de descarte. En la terminal se usa `--theoretical` y opcionalmente `--order 1`.

## ¿Qué conviene verificar?

| Pregunta | Punto de partida | Verificación |
| --- | --- | --- |
| ¿Coinciden las gráficas y el cuadro? | [Informes trimestrales](dynare_reporting.md) | Fecha de impacto, orden de los choques y convención de poda |
| ¿Identifican la persistencia las respuestas fiscales? | [Tres estudios](dynare_irf_studies.md) | Ponderadores, unidades y posible intercambio de parámetros |
| ¿A qué velocidad se ajusta la inversión? | [Costos de ajuste](dynare_pac.md) | Ponderaciones del pronóstico y fechas de la muestra |
| ¿Afectan al bienestar las promesas heredadas? | [Compromiso de Ramsey](dynare_commitment.md) | Multiplicadores iniciales, descuento y orden |
| ¿Cómo se transmite un choque fiscal entre hogares? | [Agentes heterogéneos](dynare_heterogeneity.md) | Residuos de los hogares, equilibrio de mercados y sensibilidad al horizonte |

## Cómo reproducir la verificación

De los 23 archivos de ejemplo de Dynare 7.2 con acceso a los insumos locales, **16 programas se ejecutaron en orden hasta el final**. Se excluyeron seis que solicitan observaciones artificiales. El programa PAC pide un panel hasta 3005Q1. Se pueden obtener los ponderadores estructurales. Para estimar se requieren datos observados en las fechas declaradas. Los siete tienen una solución estructural por separado. Dos solicitan historias de hogares, dos piden simulaciones de Ramsey y los restantes corresponden a Galí, Collard y PAC. Ninguno de los siete se cuenta como programa completo. El modelo HANK de dos activos con calibración interna se ejecutó al horizonte declarado, pero la respuesta de impacto es sensible a dicho horizonte. Consulte la [advertencia numérica](dynare_heterogeneity.md) antes de usar el resultado.

Desde la carpeta de la versión 7.5.0 ejecute `python tools/reference_validation/audit_dynare_native.py dynare-7.2/examples --local-inputs --structural --out audit.json` con archivos de confianza. La primera opción autoriza los archivos declarados en cada directorio. La segunda registra por separado la solución estructural de programas que solicitan muestras o carecen de observaciones para PAC. Si omite ambas opciones, obtiene la verificación estricta sin datos adicionales. No se permiten procesos externos. Completar un estudio demuestra que se ejecutó. La comparación numérica, la identificación estadística y la estabilidad exigen pruebas adicionales.

PureMacro no incluye un intérprete general de MATLAB. Al trasladar un proyecto conserve su estructura de directorios y revise por separado cada rama activa.

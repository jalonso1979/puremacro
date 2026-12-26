> 🇬🇧 [English](../dynare_migration.md) · 🇪🇸 Español

# Migre un modelo de investigación de Dynare a Python

[Descargar el cuaderno](tutorials/dynare_migration.ipynb) · [Modelos dinámicos](dynamic_models.md)

Instale la biblioteca en un entorno local de Python. Los ejemplos usan PureMacro 7.4.0. Empiece con el archivo original, revise sus insumos y verifique un resultado con interpretación económica independiente. No necesita un programa externo de solución.

## 1. Revise el proyecto antes de resolverlo

Conserve las rutas relativas de su archivo `.mod`, los archivos incluidos y las funciones auxiliares. Sustituya `source` por la ruta de su modelo. El inspector ordinario comprueba sintaxis y, si suministra datos, su estructura. El lector de OccBin también construye las ecuaciones de cada régimen y comprueba la calibración. Ninguno ejecuta el programa numérico.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import load_sw07_data

refs = files("puremacro.dsge").joinpath("_references")
source = refs.joinpath("price_signal.mod")
report = pm.dynare.inspect(source)
print(report.compatibility())
print(*report.suggestions(), sep="\n")
assert "DATA_REQUIRED" in report.compatibility()["findings"]
```

`exit_code` vale 0 si la inspección termina sin observaciones, 1 si encuentra problemas y 2 si queda incompleta. El código 0 no garantiza la existencia del equilibrio ni la identificación. Consulte `report.summary()` para ver las instrucciones exactas y `report.to_json()` para conservar un registro. Para revisar una rama de macros, use el mismo diccionario `defines=` que pasará a `pm.dynare`.

### Localice las órdenes posteriores a una instrucción de MATLAB

Un archivo de investigación suele combinar ecuaciones y comprobaciones de MATLAB. Inserte una matriz y una comprobación en una copia temporal del ejemplo de inflación. El punto y coma separa filas y el apóstrofo transpone la matriz. El inspector localiza la orden de estimación posterior.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    mixed = Path(folder) / "study.mod"
    text = source.read_text(encoding="utf8")
    script = "row = [M_.params(1); M_.params(2)]';\nassert(row(1) > 0);\n"
    mixed.write_text(text.replace("estimation(", script + "estimation(", 1), encoding="utf8")
    inventory = pm.dynare.inspect(mixed)
    print(inventory.summary())
    assert inventory.compatibility()["status"] == "blocked"
    assert inventory.compatibility()["commands"] == ["estimation"]
    assert "HOST_SCRIPT" in inventory.compatibility()["findings"]
```

Revise las líneas de origen del informe. PureMacro conserva las instrucciones de MATLAB sin evaluarlas y bloquea la ejecución aunque la inspección llegue al final del archivo. Una matriz con delimitadores emparejados, un punto y coma entre comillas o un índice como `A(1:end)` permanece dentro de la instrucción. Las órdenes dentro de un condicional, un bucle o un bloque `verbatim` también permanecen allí. Si el límite es ambiguo o una ecuación está mal formada, la inspección puede detenerse. Antes de trasladar esos pasos a Python, revise qué cambia el código de MATLAB. Continúe con el archivo original.

Con `pm.load(path).structure()` puede examinar las ecuaciones que preceden a un programa auxiliar al final del archivo, como el ciclo sobre las distribuciones previas de Smets–Wouters. La lectura se detiene si hay declaraciones o cambios de calibración posteriores que afectarían la especificación. Al llamar a `run()` se revisa el archivo completo.

## 2. Seleccione los datos observados

Aquí sólo falta una serie. Suministre el panel histórico de Smets y Wouters. El índice trimestral comienza en 1966Q1. El modelo selecciona la inflación a partir de la observación 41 y conserva 116 trimestres.

```python
data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
check = pm.dynare.inspect(source, data=data)
assert check.exit_code == 0, check.summary()
print(check.data_check, check.source_hashes)
run = pm.dynare(source, data=data)
print(run.commands_executed)
fit = run.estimation
assert len(fit.observations) == 116
print(fit.forecast_mean.infl)
```

Los ocho pronósticos comienzan al terminar la muestra observada. Si el programa declara `datafile`, puede autorizar su carpeta con `data=Path("proyecto")` tras importar `Path` desde `pathlib`. Registre la edición de los datos, las opciones de macros y las huellas de los archivos. Convierta los datos de scripts externos a una tabla verificada. PureMacro admite archivos CSV o MAT numéricos compatibles sin ejecutar scripts externos.

### Fije una fuente de datos por nombre

Para comprobar el nombre `historical` de la orden `estimation`, vincúlelo a una tabla con las columnas de `varobs`. Esta vinculación conserva una copia de la muestra y registra las fechas, frecuencia, unidades y huella digital. Si cambia el nombre o falta un trimestre, el programa se detiene antes de estimar.

```python
import pandas as pd

prices = data[["infl"]].copy()
prices.index = pd.PeriodIndex(prices.index, freq="Q")
bound = pm.dynare.bind("historical", prices, units={"infl": "100 times quarterly log change"})
assert pm.dynare.inspect(source, data=bound).exit_code == 0
checked = pm.dynare(source, data=bound).estimation
print(checked.metadata["binding"])
np.testing.assert_allclose(checked.log_scores, fit.log_scores)
```

Para archivos antiguos, PureMacro conserva los bytes originales y admite comentarios en Windows-1252 cuando el código es ASCII. Para `stoch_simul(irf=20)`, `invocation.selected_result.irfs` y el CSV ordenado muestran veinte fechas desde el impacto. El resultado completo de Python incluye además el horizonte veinte.

### ¿Por qué la inflación tiene varianza si el nivel de precios no la tiene?

Suponga que una innovación eleva la inflación en un punto porcentual. Cada trimestre persiste el 60 por ciento de la respuesta anterior. La inflación vuelve a cero, pero el cambio en el logaritmo del nivel de precios se acerca a `0.01 / (1 − 0.6) = 0.025`. Podemos verificar las dos implicaciones sin generar una muestra.

```python
with TemporaryDirectory() as folder:
    path = Path(folder) / "prices.mod"
    path.write_text("""
var inflation p;
varexo u;
model(linear);
  inflation = .6*inflation(-1) + u;
  p = p(-1) + inflation;
end;
shocks; var u; stderr .01; end;
stoch_simul(order=1, periods=0, irf=8) inflation p;
""", encoding="utf-8")
    report = pm.dynare(path).invocations[-1].selected_result

moments = report.theoretical_moments.moments
assert np.isclose(moments.loc["inflation", "Variance"], .01**2 / (1 - .6**2))
assert np.isnan(moments.loc["p", "Variance"])
np.testing.assert_allclose(report.irfs["p_u"], np.cumsum(.01 * .6**np.arange(8)))
print(moments)
```

La advertencia sobre la raíz unitaria es de esperarse. La desviación estándar incondicional de la inflación es 0.0125. El nivel de precios carece de varianza incondicional finita. Sustituir su `NaN` por cero implicaría certeza. La ejecución en orden conserva las respuestas y la descomposición de la varianza a horizontes finitos. Omite los momentos incondicionales y las participaciones a horizonte infinito de las variables expuestas a una raíz unitaria. Esto se aplica a `stoch_simul(order=1, periods=0)` sin filtros. El cálculo directo de los momentos del sistema completo sigue requiriendo estacionariedad.

## 3. Ajuste las respuestas a un choque fiscal

¿Cuánto persiste el gasto público después de un aumento imprevisto? Ajustaremos un modelo pequeño a las respuestas empíricas de los [ejemplos de Dynare 7.2](https://www.dynare.org/release/source/dynare-7.2.tar.xz). El archivo `examples/estimation/rbc_irf_matching_data.csv` contiene estimaciones de un VAR estructural con el método de Blanchard y Perotti. Utilizamos las primeras 24 respuestas trimestrales y el inverso de sus varianzas puntuales. Las ecuaciones de este ejercicio constituyen una especificación didáctica independiente.

El gasto sigue un AR(2) con raíces ordenadas. El producto responde al gasto y al producto rezagado. La identificación fija el impacto sobre el gasto en uno por ciento. Por ello ajustamos el producto a partir del periodo 1 y el gasto a partir del periodo 2. El primer periodo de Dynare corresponde al impacto `h=0` de una respuesta al impulso en PureMacro.

```python
path = refs.joinpath("fiscal_responses.mod")
print(path.read_text(encoding="utf8"))
audit = pm.dynare.inspect(path)
assert audit.exit_code == 0, audit.summary()
study = pm.dynare(path)
match = study.method_of_moments
print(match.summary())
print(match.parameters)
print(match.targets.head())
assert len(match.targets) == 47
assert match.jacobian_rank == 4 and not match.active_bounds
np.testing.assert_allclose(match.targets.weighted_squared_error.sum(),
                           match.objective, rtol=1e-12)
```

El objetivo es \(\sum_i w_i(r_i(\theta)-\hat r_i)^2\). Los mínimos cuadrados con cotas lo reducen de 201.44 a 7.81. Las cuatro estimaciones difieren en menos de 0.000009 de las obtenidas independientemente con Dynare 7.2. Compare los parámetros y la misma suma ponderada en ambos óptimos. El criterio que muestra Dynare usa otra normalización. El rango completo del jacobiano local no descarta otros óptimos. Las varianzas puntuales ignoran la covarianza entre horizontes. Estas ponderaciones por sí solas no justifican intervalos de confianza.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True)
for ax, (name, frame) in zip(axes, match.targets.groupby("variable", sort=False)):
    ax.plot(frame.period, frame.empirical, "o", label="SVAR", markersize=4)
    ax.plot(frame.period, frame.model, label="Model")
    ax.set(title=name, xlabel="t", ylabel="%")
    ax.axhline(0, color=".6", lw=.6)
    ax.legend()
fig.tight_layout()
print(match.targets.nlargest(3, "weighted_squared_error"))
```

**Ejercicio.** ¿Qué trimestres reciben las mayores ponderaciones? Compare sus contribuciones al error total. En otra copia reduzca a .95 la cota superior de la raíz persistente. Examine `active_bounds` y el cambio en el ajuste antes de interpretar la persistencia estimada.

## 4. Guía de compatibilidad

| Instrucción de Dynare | Alcance nativo de esta versión | Verificación |
|---|---|---|
| `var`, `model`, `steady_state_model`, `#`, `@#include` | Ecuaciones con nombre, parámetros calibrados, macros acotadas y funciones escalares reconocidas | [Fechas, sustituciones y funciones](dynare_port.md) |
| `trend_var`, `var(deflator=...)` | Leyes de crecimiento compatibles y ecuaciones homogéneas | [Capital por unidad de tecnología](dynare_trends.md) |
| `steady`, `check`, `resid`, `model_info` | Diagnósticos estáticos en orden | [Inspección](dsge_mod_inspection.md) |
| `stoch_simul` | Perturbación hasta tercer orden con opciones compatibles. Revise el orden de los choques y la definición de respuesta no lineal | [Avisos de corrección](ADVISORY.md) |
| `shocks(learnt_in=...)`, `endval`, `rplot` | Revisiones fechadas con horizonte fijo | [Planes condicionales](dynare_native.md) |
| `occbin_constraints` | Una o dos restricciones, aproximación de primer orden por tramos | [Residuos originales](occbin_mod.md) |
| `osr`, `ramsey_model` | Reglas simples de primer orden y compromiso lineal cuadrático | [Política](dynare_policy.md) |
| `estimated_params`, `estimation` | Opciones de verosimilitud de primer orden, moda, posterior, filtrado y pronósticos | [Estimación](dynare_estimation_workflow.md) y [posterior](dynare_posterior.md) |
| `matched_irfs`, `method_of_moments` | Ajustes de primer orden con ponderaciones diagonales positivas, parámetros acotados y distribuciones beta opcionales | [Tres estudios fiscales](dynare_irf_studies.md) |

Especifique un valor por fecha o intervalo. Un único escalar se aplica a todas las fechas. La ponderación predeterminada es uno. Declare las series en `varobs` y la desviación estándar o varianza de la innovación. PureMacro mantiene fija la covarianza declarada de las innovaciones al cambiar los parámetros estructurales. Para dar estabilidad al cálculo, el optimizador reescala todas las ponderaciones por el mismo factor e informa la suma ponderada original. Para verificar la identificación local compara los valores singulares del jacobiano de las respuestas, normalizado por columnas, con \(10^{-7}\) veces su mayor valor singular. Por ejemplo, si dos parámetros sólo aparecen como producto, las respuestas no permiten distinguirlos. El [ejemplo RBC de tres estudios](dynare_irf_studies.md) también usa datos CSV, vectores, una función de escala, muestreo por cortes y una moda posterior. Quedan fuera las matrices de ponderaciones no diagonales.

Para scripts generales de MATLAB, informes externos, modelos PAC y declaraciones especializadas de agentes heterogéneos, consulte los diagnósticos y la [referencia de Dynare](https://www.dynare.org/manual/the-model-file.html). La coincidencia en un conjunto de ejemplos no demuestra compatibilidad con todas las opciones.

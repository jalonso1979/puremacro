> 🇬🇧 [English](../dsge_language.md) · 🇪🇸 Español

# Cómo escribir, diagnosticar y resolver un modelo DSGE

[Descargar el cuaderno](tutorials/dsge_language.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Un banco central sube su tasa de interés de referencia cuando aumenta la inflación. ¿Basta esta regla para determinar un equilibrio único? Escriba la regla una sola vez, identifique qué ecuaciones debe resolver simultáneamente y examine qué pasa si el banco central responde con menor intensidad. El ejemplo describe una economía teórica con periodos trimestrales. Las tasas se expresan en decimales. El cuaderno requiere PureMacro 7.4.0 y sus dependencias numéricas. Puede ejecutarlo sin conexión a internet.

## 1. Comience con el archivo del modelo

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import ModExecutionError, inspect_mod, read_mod

references = files("puremacro.dsge").joinpath("_references")
path = references.joinpath("nk_policy.mod")
source = path.read_text(encoding="utf-8")
print(source)
report = inspect_mod(path, ordered=True)
assert report.exit_code == 0, report.summary()
model = pm.load(path)
print(model.structure().to_frame())
```

Cada ecuación termina con un punto y coma. Un nombre sin índice se refiere al trimestre actual, `(+1)` al siguiente y `(-1)` al anterior. En la solución local con expectativas racionales, el adelanto en la ecuación IS representa una esperanza condicional. Use `#` para definir una expresión local del modelo. Al compilar cada ecuación, PureMacro sustituye el nombre por la expresión correspondiente. Las etiquetas de las ecuaciones aparecen también en los informes de residuos y diagnósticos.

```text
model;
    # neutral = 1/beta - 1;
    [name='Demand'] demand = rho*demand(-1) + eps;
    [name='IS'] gap = gap(+1) - (rate - inflation(+1) - neutral) + demand;
    [name='Phillips'] inflation - pi_bar = beta*(inflation(+1) - pi_bar) + kappa*gap;
    [name='Taylor rule'] rate = neutral + pi_bar + phi*(inflation - pi_bar);
end;
```

La demanda es la única variable de estado rezagada. La brecha del producto y la inflación aparecen con adelantos. La tasa de interés solo aparece en el periodo actual. Si se mantienen fijos los adelantos, los rezagos y las innovaciones, el primer bloque determina la demanda. Las otras tres ecuaciones forman un bloque simultáneo. `model.structure()` busca emparejar el mayor número posible de ecuaciones con variables del periodo actual y después agrupa las variables que dependen unas de otras. `structural_rank` indica cuántas variables logró emparejar. Aun con un emparejamiento completo, una cancelación exacta o un valor particular de algún parámetro puede hacer singular la matriz jacobiana al evaluarla numéricamente.

## 2. Vincule un parámetro con una meta

Una tasa de interés real trimestral de 1% implica un factor de descuento de \(1/1.01\). Una asignación como `beta=.99;` fuera de los bloques fija un valor inicial. Para conservar la relación entre la tasa y el factor de descuento cuando cambie la tasa, escriba la fórmula en el bloque que define el estado estacionario de forma analítica.

```text
steady_state_model;
    beta = 1/(1 + real_rate);
    gap = 0;
    demand = 0;
    inflation = pi_bar;
    rate = real_rate + pi_bar;
end;
```

```python
base = model.spec
higher = base.recalibrate({"real_rate": .02})
assert base.calibrated_parameters == ("beta",)
np.testing.assert_allclose(base.parameter_values["beta"], 1 / 1.01)
np.testing.assert_allclose(higher.parameter_values["beta"], 1 / 1.02)
np.testing.assert_allclose([base.steady()["rate"], higher.steady()["rate"]], [.015, .025])
print(higher.parameter_values)
```

`recalibrate` devuelve una nueva especificación. Vuelve a evaluar el bloque en el orden en que está escrito y actualiza los parámetros, los niveles de las variables endógenas, los valores iniciales y las escalas declaradas para los choques. Asigne cada parámetro calculado una sola vez, antes de usarlo por primera vez. Modifique los parámetros de entrada, como `real_rate`. Si intenta cambiar `beta` directamente, obtendrá un error. PureMacro evalúa las expresiones externas a los bloques al leer el archivo. Asigne un valor inicial válido a cada parámetro de entrada. Escriba las identidades que desee reutilizar dentro del bloque o como expresiones locales del modelo que solo dependan de parámetros. Si una variable auxiliar del bloque tiene el mismo nombre que una expresión local del modelo, la primera tiene prioridad.

## 3. Distinga los residuos, la determinación del equilibrio y la solución

El programa incluido en PureMacro muestra primero la estructura y después ejecuta `steady; resid; check; model_diagnostics;`. El último comando, `stoch_simul(order=1, irf=8, nograph) gap inflation rate demand;`, calcula los momentos teóricos y las funciones de impulso-respuesta. Con el valor predeterminado `periods=0` no se genera ninguna muestra. `model.run()` ejecuta el archivo en orden. Si solo necesita la regla de decisión local, use `model.solve(order=1)`.

```python
out = model.run()
print(out.to_frame())
print(out.check.to_frame())
assert out.resid.abs().max() < 1e-12
assert out.model_diagnostics.static_rank == 4
assert out.check.is_determinate
assert out.check.n_forward == out.check.n_explosive == 2
assert out.stoch_simul.simulated_moments is None
```

Dos raíces se encuentran fuera del círculo unitario y el subespacio estable abarca la única dirección predeterminada. El comando `check;` elimina las columnas de las variables estáticas antes de contar las raíces. Al aplicar el método de Python `solution.check()` a un modelo ya resuelto, se obtiene el informe de un sistema apilado que puede incluir raíces infinitas adicionales. Compare los modos estables y las implicaciones económicas de ambas representaciones.

Compruebe a mano la respuesta de la brecha del producto. Escriba \(x_t=a d_t\) y \(\pi_t-\bar\pi=b d_t\), donde \(\rho\) mide la persistencia de la demanda. De la curva de Phillips se obtiene \(b=\kappa a/(1-\beta\rho)\). Al sustituir la regla de política monetaria en la ecuación IS se llega a la siguiente expresión para el coeficiente de respuesta de la brecha del producto.

\[
a = \left[1-\rho+\frac{(\phi-\rho)\kappa}{1-\beta\rho}\right]^{-1}.
\]

```python
p = base.parameter_values
a = 1 / (1 - p["rho"] + (p["phi"] - p["rho"]) * p["kappa"] / (1 - p["beta"] * p["rho"]))
response = out.stoch_simul.irfs["gap_eps"]
np.testing.assert_allclose(response.loc[0:7], .01 * a * p["rho"] ** np.arange(8), atol=1e-12)
print(response.loc[0:7])
```

El efecto inicial es de aproximadamente 0.01863. PureMacro lo ubica en el horizonte cero. Los primeros ocho valores corresponden a los periodos del 1 al 8 de Dynare. Las pruebas del repositorio comparan los cuatro niveles de estado estacionario, tres raíces complejas y 32 valores de las funciones de impulso-respuesta con los resultados de una ejecución independiente en Dynare 7.2. Para actualizar los valores de referencia del repositorio, ejecute `tools/reference_validation/export_dynare_policy.m` en Octave. Antes de hacerlo, configure `DYNARE_MATLAB` para que apunte al directorio `matlab` de su instalación de Dynare.

## 4. Identifique la primera instrucción que falla

Inserte una revisión de residuos antes de resolver el modelo. En este ejercicio, `initval` fija deliberadamente la tasa de interés y la inflación iniciales en cero. `resid(non_zero)` filtra los residuos que se muestran en pantalla. El resultado de esa llamada conserva la serie completa.

```python
probe = read_mod(source.replace("steady;", "resid(non_zero); steady;", 1))
attempt = probe.execute_mod_commands()
before = attempt.invocations[1]
print(before.selected_result)
assert len(before.result) == 4 and before.result.abs().max() > .001
assert attempt.resid.abs().max() < 1e-12

try:
    base.recalibrate({"phi": .75}).execute_mod_commands()
except ModExecutionError as exc:
    partial = exc.results
    print(partial.check.bk_status)
    print(partial.invocations[-1].error)
    assert partial.check.n_explosive == 1 and not partial.check.is_determinate
    assert partial.invocations[-1].command == "stoch_simul"
else:
    raise AssertionError("Expected indeterminacy")
```

Cuando el banco central responde con menor intensidad, queda una sola raíz explosiva para dos variables con adelantos. Sigue existiendo un estado estacionario, pero el equilibrio local deja de ser único. Aunque falle el cálculo de la regla de decisión, puede consultar los diagnósticos previos. Si solo desea estudiar las raíces, termine el archivo con `check;`. Desde la línea de comandos, `puremacro-dynare execute nk_policy.mod --outdir results` guarda informes numerados. Si una instrucción falla, los informes incluyen los diagnósticos que ya se habían completado.

## 5. Elimine el rezago o pase a un modelo más grande

Un precio que depende de las expectativas puede responder de inmediato a una innovación independiente, incluso sin variables de estado rezagadas. En este ejemplo la única solución acotada es \(y_t=2e_t\). La desviación estándar de la innovación es de 0.3.

```python
price = read_mod("""
var y; varexo e;
model; y=.5*y(+1)+2*e; end;
steady; check;
shocks; var e; stderr .3; end;
stoch_simul(order=1, irf=3, nograph);
""")
small = price.execute_mod_commands()
assert small.stoch_simul.dr.ghx.shape == (1, 0)
np.testing.assert_allclose(small.stoch_simul.irfs["y_e"], [.6, 0, 0, 0], atol=1e-12)

large = pm.load(references.joinpath("sw07_pfeifer.mod")).structure()
print(large.summary())
assert large.structural_rank == 40
print([row.name for row in large.equations if "pinf" in row.forward])
```

Para los sistemas que solo tienen variables con adelantos y para los sistemas estáticos, PureMacro admite soluciones de primer orden. Especifique `order=1` porque el comando `stoch_simul;` sin opciones solicita una solución de segundo orden. El último ejemplo lee las ecuaciones del modelo de Smets y Wouters incluido en PureMacro y presenta su estructura. El ejercicio omite los programas externos y los comandos de estimación del modelo.

Consulte la [referencia de ejecución de comandos en orden](dsge_mod_inspection.md) para conocer las opciones admitidas, la guía de [ecuaciones no lineales](dsge_nonlinear.md) para problemas con condiciones de frontera y la guía de [estimación con datos observados](dynare_estimation_workflow.md) para ver un ejemplo de cálculo de la verosimilitud.

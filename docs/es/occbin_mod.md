> 🇬🇧 [English](../occbin_mod.md) · 🇪🇸 Español

# ¿Cuándo llega a cero la inversión?

[Descargar el cuaderno](tutorials/occbin_mod.ipynb) · [Comandos de Dynare](dsge_language.md)

Ante un choque adverso, la solución sin restricciones puede prescribir inversión bruta negativa. Resuelva dos veces el archivo `.mod` original de Dynare para averiguar cuándo cambia la respuesta al imponer irreversibilidad. Cada ejercicio usa un choque determinista declarado en el archivo. No se generan observaciones.

## 1. Ejecute el archivo original

El archivo incluido `investment_floor.mod` es idéntico, byte por byte, a `curso/modelos/a4_inversion_occbin.mod`. Para ejecutar un modelo que use las mismas construcciones, sustituya `path` por la ruta a su archivo. No necesita un archivo complementario.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

path = files("puremacro.dsge").joinpath("_references/investment_floor.mod")
model = pm.load(path)
print(model.kind, model.spec.constraint_name, model.spec.shock, model.spec.shock_size)
print(path.read_text(encoding="utf-8"))
productivity = model.run()
assert productivity.converged and productivity.binding_periods == 0
np.testing.assert_allclose(productivity.path, productivity.linear_path, atol=1e-12, rtol=0)
```

El choque inicial es `e_a = log(0.90)`. En el primer periodo `j` vale aproximadamente −0.0120. Esta variable mide la diferencia entre la inversión y su nivel estacionario, dividida por el capital estacionario. La inversión bruta por unidad de capital estacionario es `delta + j`. Con `delta = .025`, el límite es `j = -.025`, así que la inversión sigue siendo positiva.

## 2. Active la otra rama de la macro

La opción `-DCHOQUE_EQUIPO=1` de Dynare selecciona una caída en la eficiencia de la inversión. Use `defines` para la macro del preprocesador y `params` para la calibración económica. Como el archivo usa `@#ifdef`, asignar cero a la macro también selecciona el choque de equipo. Omita la definición para volver al caso inicial.

```python
other = pm.load(path, defines={"CHOQUE_EQUIPO": 1})
assert other.source_hashes == model.source_hashes
equipment = other.run()
assert equipment.converged
bound = equipment.path.index[equipment.regime_history == 1].tolist()
assert bound == [1, 2, 3]
table = equipment.path[["j", "xi"]].copy()
table["j_linear"] = equipment.linear_path["j"]
table["regime"] = equipment.regimes
print(table.head())
```

El choque `e_q = log(0.70)` llevaría `j` a −0.03929 al impacto. La ecuación activa impone `j = -delta` durante los periodos 1 a 3. El multiplicador `xi` cae de 0.10671 a 0.02327 en esos periodos y vuelve a cero en el cuarto. Las fechas empiezan en uno.

En una terminal, desde la carpeta que contiene `investment_floor.mod`, ejecute cualquiera de estos comandos. Se generan `occbin_piecewise.csv`, `occbin_linear.csv`, `occbin_regimes.csv` y `command_summary.json`. Los primeros tres archivos comparten un índice de periodos que comienza en uno.

```bash
puremacro-dynare execute investment_floor.mod --outdir productivity
puremacro-dynare execute investment_floor.mod -DCHOQUE_EQUIPO=1 --outdir equipment
```

## 3. Verifique la interpretación económica y las ecuaciones

La restricción es \(I_t/\bar K=\delta+j_t\geq 0\). El multiplicador satisface \(\xi_t\geq 0\) y \(\xi_t(\delta+j_t)=0\). Por ello, si el multiplicador es positivo, la inversión bruta debe ser cero.

```python
delta = other.spec.parameter_values["delta"]
for result in (productivity, equipment):
    investment = delta + result.path["j"]
    multiplier = result.path["xi"]
    assert investment.min() >= -1e-9 and multiplier.min() >= -1e-9
    np.testing.assert_allclose(investment * multiplier, 0., atol=1e-9)
    print(result.binding_periods, result.max_residual)
    assert result.max_residual < 1e-12
```

La última prueba evalúa las ecuaciones del régimen seleccionado en cada fecha. Para el último adelanto usa la regla de decisión sin restricciones. En una comparación independiente con Dynare 7.2 y Octave 11.3.0, la diferencia absoluta máxima para los dos choques, las ocho variables y las 160 fechas fue menor a 1.52 × 10⁻¹⁵ en las trayectorias restringidas y a 2.38 × 10⁻¹⁵ en las trayectorias sin restricciones. Las pruebas usan `tests/fixtures/dynare_irf/occbin_investment.json` y una tolerancia de 10⁻¹².

## 4. ¿Qué cambia cuando se alcanzan dos límites a la vez?

En `two_floors.mod` una contracción de la demanda reduce la brecha del producto `x`. La política monetaria tiene un límite para bajar la tasa de interés. La inversión bruta tiene su propio límite inferior. El modelo mide la tasa `r` y la inversión `inv` como desviaciones respecto de sus niveles estacionarios. Ambas cumplen \(r_t \geq -\bar r\) e \(inv_t \geq -\bar i\). Una transferencia temporal compensa el 5% de la contracción de la demanda solo cuando **ambas** restricciones están activas.

```text
[name='relief',relax='RATE'] support=0;
[name='relief',bind='RATE',relax='INV'] support=0;
[name='relief',bind='RATE,INV'] support=-rebate*g;
```

Estas tres variantes describen la misma ecuación. La primera cubre los dos estados de `INV` cuando `RATE` está holgada. Las otras dos cubren cada caso cuando se alcanza el límite de la tasa. En cada régimen debe aplicar exactamente una variante por ecuación. El orden en `occbin_constraints` determina los códigos. Aquí 0 significa que ninguna restricción está activa, 1 que solo se alcanzó el límite de la tasa, 2 que solo se alcanzó el de la inversión y 3 que se alcanzaron ambos.

```python
pair = files("puremacro.dsge").joinpath("_references/two_floors.mod")
floors = pm.load(pair)
print(floors.spec.constraint_names)
joint = floors.run()
room = pm.load(pair, defines={"RATE_ROOM": 1}).run()
assert joint.converged and room.converged
print(joint.binding_history.head(6))
assert joint.binding_history.sum().to_dict() == {"RATE": 5, "INV": 3}
assert joint.binding_periods == 5
assert joint.regimes[:6] == [3, 3, 3, 1, 1, 0]
assert room.regimes[:3] == [2, 0, 0]
np.testing.assert_allclose(joint.path.support.iloc[:4], [.002, .0015, .001125, 0.])
```

Los dos límites se alcanzan durante los primeros tres trimestres. En los trimestres 4 y 5 solo la tasa sigue en su límite. `binding_periods` cuenta cinco fechas con al menos una restricción activa. Cuando `RATE_ROOM` amplía el margen para bajar la tasa de 0.0125 a 0.06, la tasa queda por encima del límite. La inversión llega a su mínimo durante un trimestre y la transferencia nunca se activa.

## 5. ¿Cuándo conocen los agentes el siguiente choque?

La rama `DATED` declara seis innovaciones en cinco fechas. Un intervalo aplica el mismo valor en cada periodo, por lo que tanto en el periodo 6 como en el 7 la demanda recibe un choque de −0.02. En el periodo 3 los choques de demanda y política monetaria llegan juntos.

```text
shocks(surprise);
    var e; periods 1, 3, 6:7; values (-.04), (.035), (-.02);
    var policy_shock; periods 3, 5; values (-.02), (.01);
end;
```

En cada fecha con sorpresas, el algoritmo parte del estado heredado del periodo anterior, aplica los choques de esa fecha y calcula un pronóstico condicional con innovaciones posteriores iguales a cero. Las sorpresas futuras pueden cambiar las decisiones posteriores. Las primeras dos decisiones deben coincidir con las del ejercicio anterior.

```python
dated = pm.load(pair, defines={"DATED": 1})
print(dated.spec.surprises)
response = dated.run()
assert response.converged and response.max_residual < 1e-12
np.testing.assert_allclose(response.path.loc[:2], joint.path.loc[:2], atol=1e-12, rtol=0)
forecast = response.expected_next.loc[2, "x"]
realized = response.path.loc[3, "x"]
print(forecast, realized)
assert forecast < -.06 and realized > .05
np.testing.assert_allclose(
    response.path.pi,
    .99 * response.expected_next.pi + .08 * response.path.x,
    atol=1e-12, rtol=0,
)
```

En el periodo 2 se pronostica una brecha del producto de −0.06871 para el periodo 3. Tras las dos sorpresas llega a +0.05200. La curva de Phillips del periodo 2 usa la inflación esperada de `expected_next`. Sustituirla por la inflación observada en el periodo 3 daría información anticipada a los hogares. La verificación de residuos usa siempre el adelanto condicional. La trayectoria sin restricciones usa las mismas fechas de llegada de las sorpresas.

Ejecute `puremacro-dynare execute two_floors.mod -DDATED=1 --outdir dated` desde la carpeta del modelo. La exportación incluye `occbin_expected_next.csv` con filas por **fecha de elaboración del pronóstico**, las columnas `bind_RATE` y `bind_INV` en la tabla de regímenes y la lista de innovaciones en el resumen JSON. Se compararon las tres ramas con Dynare 7.2 y Octave 11.3.0. La máxima diferencia absoluta en las 40 fechas y ocho variables fue inferior a \(10^{-15}\) para ambas trayectorias. El archivo `tools/reference_validation/export_dynare_two_floors.m` reproduce la referencia desde el modelo incluido.

## 6. ¿Qué sucede si las ecuaciones son no lineales?

El modelo de crecimiento de `irreversible_growth.mod` tiene trabajo fijo, utilidad logarítmica y producción \(Y_t=\exp(z_t)K_{t-1}^\alpha\). La inversión debe cubrir una fracción \(\phi\) de su nivel estacionario. El valor inicial es \(\phi=0\). La rama `REPLACEMENT` exige un 80 por ciento. En el periodo 1 llega una sorpresa negativa de productividad. La macro `LATER` agrega una recuperación en el periodo 3.

El archivo usa `model;` y especifica `steady_state_model;`. PureMacro calcula el equilibrio sin restricciones una sola vez y aproxima todos los regímenes en ese mismo punto. Allí, la ecuación de inversión mínima tiene residuo \((1-\phi)\bar I\). Conservar esta constante permite obtener el límite correcto. Omitirla fijaría la inversión en su nivel estacionario mientras la restricción estuviera activa.

```python
growth = files("puremacro.dsge").joinpath("_references/irreversible_growth.mod")
zero_floor = pm.load(growth).run()
replacement = pm.load(growth, defines={"REPLACEMENT": 1}).run()
recovery = pm.load(growth, defines={"REPLACEMENT": 1, "LATER": 1}).run()
assert all(r.converged for r in (zero_floor, replacement, recovery))
print(replacement.steady_state)
print(replacement.path[["k", "inv", "mu"]].head(12))
floor = .8 * replacement.steady_state["inv"]
np.testing.assert_allclose(replacement.path.loc[:11, "inv"], floor, atol=1e-12)
assert replacement.path.loc[12, "inv"] > floor
assert zero_floor.binding_periods == recovery.binding_periods == 2
np.testing.assert_allclose(recovery.expected_next.loc[2], replacement.path.loc[3], atol=1e-12)
print(replacement.max_residual, replacement.max_nonlinear_residual)
assert replacement.max_residual < 1e-12
assert replacement.max_nonlinear_residual > .16
```

Con el límite más alto, la inversión permanece en su mínimo durante once periodos. La recuperación imprevista reduce el episodio a dos. Las trayectorias y los pronósticos en `expected_next` usan los niveles de las variables declaradas. Reste `replacement.steady_state` de `replacement.path` para obtener las desviaciones respecto al equilibrio.

**Los dos residuos responden a preguntas distintas.** `max_residual` comprueba las ecuaciones de primer orden del régimen elegido. `max_nonlinear_residual` evalúa las ecuaciones originales con esas trayectorias y sus pronósticos a un periodo. Este último es un diagnóstico local que no integra la incertidumbre futura. El choque de −0.35 ilustra la diferencia. Al impacto, la aproximación predice \(0.65\bar Y\) y la función de producción da \(\exp(-0.35)\bar Y\). La diferencia es de unas 0.165 unidades. La discrepancia entre los dos programas en las trayectorias lineales por tramos es inferior a \(2\times10^{-13}\). Este acuerdo por sí solo no establece la precisión de la aproximación de primer orden.

## 7. Abra el ejemplo RBC original de Dynare

Si dispone de la distribución del código fuente de Dynare 7.2, puede ejecutar este ejemplo opcional desde su carpeta superior. El [manual de Dynare](https://www.dynare.org/manual/the-model-file.html#occasionally-binding-constraints-occbin) explica la sintaxis de los cambios de régimen. Las llamadas de Python funcionan sin instalar Dynare.

```text
from pathlib import Path
import puremacro as pm

example = Path("dynare-7.2/examples/occbin/rbc_occbin.mod")
rbc = pm.load(example).run()
print(rbc.binding_history.sum())
print(rbc.graph_frame().head())
rbc.plot_declared().savefig("investment.png")
```

El archivo original usa dos restricciones sobre la misma serie de inversión logarítmica. En los 200 periodos verificados, `IRR` se activa en cinco fechas e `INEG` en 89. Ambas historias coinciden con las de Dynare 7.2 bajo Octave 11.3. Las ocho variables de ambas soluciones difieren en menos de \(10^{-15}\). Octave terminó la solución numérica, pero carecía de herramientas gráficas. La figura se produjo en Python. El programa `tools/reference_validation/compare_dynare_occbin.py` del repositorio verifica los resultados. Indique con `--official` la ruta al archivo original y con `--outdir` una carpeta nueva. Añada `--trusted` únicamente después de revisar el código que ejecutará en Octave.

## Archivos compatibles

- Tanto `read_occbin_mod(path)` como `pm.load(path)` admiten `model(linear)` o ecuaciones suaves en `model` con adelantos y rezagos de hasta un periodo y una o dos restricciones con nombre. Use `steady_state_model` para dar los niveles analíticos o `initval` para iniciar una solución numérica al ejecutar el programa. A falta de ambos bloques, el equilibrio sin restricciones debe cumplirse en cero. Consulte `constraints` en el resultado si los límites dependen de un estado estacionario numérico.
- Cada comparación `bind` o `relax` admite una variable contemporánea más o menos un escalar. El escalar puede usar `STEADY_STATE(variable)`. Por ejemplo, `log_Invest-log(steady_state(Invest))<log(phi)` compara el logaritmo de la inversión con su valor estacionario ajustado por un margen. Para condiciones con varias variables, defina una ecuación auxiliar. Al omitir `relax` se usa el complemento de `bind` evaluado en el nivel actual. Si la ecuación activa fija la variable en el límite, defina una condición de salida separada con el multiplicador.
- Escriba un bloque `shocks(surprise)` y termine con `occbin_setup; occbin_solver(simul_periods=40);`. El comando `steady;` puede aparecer antes o después de las sorpresas. El bloque ordinario `shocks` con declaraciones `stderr` independientes fija la covarianza de referencia. Los choques fechados usan los valores indicados directamente. Las fechas comienzan en uno. Indique un escalar por fecha o intervalo inclusivo y escriba las expresiones entre paréntesis. Se rechazan asignaciones repetidas del mismo choque en una fecha y fechas fuera del horizonte.
- La opción `simul_check_ahead_periods` establece la ventana mínima de pronóstico en cada fecha de sorpresa. Una lista final `occbin_graph` puede seleccionar variables endógenas y choques declarados. Use `graph_frame()` para los datos y `plot_declared()` para la gráfica. El horizonte, la ventana de pronóstico y el número de innovaciones tienen un máximo de 100,000 cada uno. El trabajo total queda acotado por \(\sum_t \max(T-t+1,H)(n_y^2+n_e)\leq 20\,000\,000\), donde \(H\) es la ventana mínima solicitada o cero. La suma incluye la fecha 1 y cada fecha posterior con alguna innovación distinta de cero.

Si un pronóstico condicional no converge o una restricción sigue activa en su última fecha evaluada, use el resultado sólo como diagnóstico. Amplíe la ventana de pronóstico y compruebe de nuevo la convergencia.

> 🇬🇧 [English](../dynare_pac.md) · 🇪🇸 Español

# Estimación de costos de ajuste de la inversión

[Descargar el cuaderno](tutorials/dynare_pac.ipynb)

¿Qué parte de la brecha entre la inversión observada y la deseada se cierra en un trimestre? En este ejemplo de costos de ajuste polinomiales (PAC), la inversión deseada equivale al 15 por ciento del PIB real. Esta proporción y la regla de pronóstico son supuestos ilustrativos. Estimaremos los coeficientes de ajuste con observaciones trimestrales del PIB y la inversión de Estados Unidos.

## Resolver la regla de pronóstico

El VAR auxiliar pronostica el crecimiento de la meta. La ecuación de inversión usa la brecha y el crecimiento de la inversión del trimestre anterior. El término de expectativas depende de los mismos parámetros de ajuste. Al cambiar cualquiera de ellos cambian las ponderaciones del pronóstico.

```python
import pandas as pd
from puremacro.datasets import load_macro_quarterly
from puremacro.dsge import read_pac

source = """
var x z;
varexo u e;
parameters k b r a;
k=.3; b=.95; r=.6; a=.2;
var_model(model_name=forecast, eqtags=['output']);
pac_model(model_name=invest, auxiliary_model_name=forecast, discount=b);
model;
 [name='output'] diff(log(x)) = r*diff(log(x(-1))) + u;
 [name='adjustment'] diff(log(z)) = k*(log(x(-1))-log(z(-1)))
                  + a*diff(log(z(-1))) + pac_expectation(invest) + e;
end;
pac.initialize('invest');
pac.update.expectation('invest');
"""
model = read_pac(source)
print(model.companion, model.weights, model.transition, sep="\n")
```

Para este proceso escalar de crecimiento, el coeficiente del pronóstico es
\(h=kr(1-a b^2 r)/(1+(k-1-a)br+a b^2 r^2)\).
El algoritmo suma la serie infinita de pronósticos mediante un polinomio matricial. Verifica la convergencia y admite una constante sin dividir entre la diferencia de uno y una raíz unitaria.

## Estimar la ecuación con niveles observados

```python
us = load_macro_quarterly()
panel = pd.DataFrame({"x": .15*us.real_gdp, "z": us.real_investment})
fit = model.fit(panel, initial={"k": .1, "a": .3}, first="1960Q1", last="2019Q4")
assert fit.nobs == 240
print(fit.estimates, fit.standard_errors, fit.ssr)
print(fit.solution.weights)
```

Los datos incluidos dan una tasa de corrección cercana a 0.046 y un coeficiente de rezago cercano a 0.206. Estas estimaciones dependen de la proporción elegida, la regla de pronóstico y el factor de descuento. La solución inicial se conserva en `model`. Los errores estándar siguen la convención de Dynare para la estimación PAC por mínimos cuadrados no lineales. La covarianza usa ponderaciones de Bartlett sobre los productos del residuo por su gradiente, con un número de rezagos igual a la raíz cuarta del tamaño de la muestra redondeada al entero más cercano. Compare `fit.standard_errors` con la aproximación homocedástica local en `fit.homoskedastic_standard_errors`. Ambas se omiten cuando la tasa de corrección alcanza un límite. El resultado incluye la variable dependiente en diferencias (`lhs`), `fitted`, `residuals`, `covariance`, `student`, `s2` y `r_squared`.

Conserve las observaciones previas a la muestra. Use fechas consecutivas, valores positivos para las variables en logaritmos y omita la innovación de la ecuación PAC. El estimador recalcula las ponderaciones en cada evaluación. Para ejecutar el mismo ejercicio desde un archivo, agregue estas instrucciones al modelo y pase `data=panel` a `pm.dynare.inspect(path)` y `pm.dynare(path)`.

```text
clear guesses
guesses.k=.1;
guesses.a=.3;
pac.estimate.nls('adjustment', guesses, panel, 1960Q1:2019Q4, 'fmincon');
```

El resultado queda en `run.estimation`. Para las opciones admitidas `fmincon` y `lsqnonlin`, SciPy resuelve el problema de mínimos cuadrados no lineales con cotas mediante su algoritmo de región de confianza reflectante. La tasa de corrección queda entre cero y uno. Los comandos del archivo requieren un `PeriodIndex` trimestral e incluyen ambas fechas.

## Leer una meta compuesta

Pase el archivo original `examples/semistructural/pac_model.mod` de Dynare 7.2 a `read_pac(path)`. La meta combina un nivel estacionario (`ll`) y un componente no estacionario pronosticado en diferencias (`dd`). También se admite un componente no estacionario pronosticado en niveles (`dl`). Sólo los componentes no estacionarios y la constante entran en la brecha rezagada. Cada fila de `weights` precede a la agregación y a la corrección por crecimiento. Las ecuaciones en niveles usan `intercept`, `transition` e `impact` en el orden de declaración de variables y choques, con los rezagos del más reciente al más antiguo.

## Revisar el periodo de estimación original

El archivo solicita `2005Q1:2005Q1+4000`. La fecha final es 3005Q1. Al contar ambos extremos se obtienen **4,001 trimestres**, más tres trimestres previos desde 2004Q2. La inspección señala `DATA_REQUIRED` en la línea de estimación. Para un panel que termina en 2026, devuelve `DATA_SCHEMA`. El comando conserva las fechas originales, sin acortar la muestra, rellenar huecos ni cambiar las fechas de los datos.

Para esta secuencia de instrucciones, `data=` proporciona el panel observado en lugar de la serie artificial `TrueData`. Las condiciones iniciales y `simul_backward_model` quedan registradas como fuentes sustituidas. Ninguna se ejecuta. El lector comprueba la copia a `edata` y la indicación de marcar la innovación PAC `ez` como faltante. El panel del usuario queda intacto. El modelo conserva sus diferencias, logaritmos y tasas de crecimiento rezagadas. Otros programas o transformaciones de datos detienen la ejecución.

Pruebe **otro ejercicio** con un periodo elegido explícitamente dentro del intervalo disponible en los datos de Estados Unidos. Aquí usamos la tasa observada de fondos federales como variable estacionaria `y`. Es una ilustración de los comandos con datos observados y no una réplica de la estimación con datos artificiales.

Para el último bloque opcional, descomprima el archivo de Dynare 7.2 junto al cuaderno.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import puremacro as pm

path = Path("dynare-7.2/examples/semistructural/pac_model.mod")
if path.is_file():
    observed = panel.assign(y=us.fed_funds)
    report = pm.dynare.inspect(path, data=observed)
    print(report.suggestions())
    assert report.issues[0].code == "DATA_SCHEMA"

    with TemporaryDirectory() as folder:
        study = Path(folder) / "observed.mod"
        study.write_text(path.read_text().replace("2005Q1+4000", "2019Q4"))
        run = pm.dynare(study, data=observed)
        assert run.estimation.nobs == 60
        print(run.commands_executed, run.estimation.estimates)
```

Para ejecutar sólo los comandos estructurales en un archivo, termine con `pac.update.expectation` o `pac.print`. La actualización devuelve la solución y el comando de impresión devuelve una tabla de coeficientes.

## ¿Cómo cambia el pronóstico cuando se mueve la tendencia?

Suponga que una meta `x` vuelve gradualmente a una caminata aleatoria `tau`. En `trend_component_model`, `eqtags` ordena las ecuaciones de pronóstico y `targets` identifica las caminatas aleatorias por su etiqueta. En este ejemplo `x` corrige 30 por ciento de la brecha previa y conserva parte de su impulso anterior. Una fracción `m` de los agentes sigue la regla óptima. El resto responde a `e`.

```python
import numpy as np

trend_source = '''
var z tau x;
varexo e w u;
parameters a p k b m;
a=-.3; p=.4; k=.2; b=.8; m=.65;
trend_component_model(model_name=forecast, eqtags=['dx','permanent'],
                      targets=['permanent']);
pac_model(model_name=invest, auxiliary_model_name=forecast, discount=b);
model;
  [name='permanent'] tau = tau(-1) + w;
  [name='dx'] diff(x) = a*(x(-1)-tau(-1)) + p*diff(x(-1)) + u;
  [name='change'] diff(z) = m*(k*(x(-1)-z(-1)) + pac_expectation(invest)) + (1-m)*e;
end;
pac.initialize('invest');
pac.update.expectation('invest');
'''
trend = read_pac(trend_source)
print(trend.companion, trend.weights, trend.transition, trend.impact, sep="\n")
np.testing.assert_allclose(trend.companion.iloc[0], [1.1, .3, -.4, 0])
np.testing.assert_allclose(trend.impact.loc["z"], [.35, 0., 0.])
```

**Interprete la primera fila.** Al sustituir \(\Delta x_{t-1}=x_{t-1}-x_{t-2}\) se obtiene \(x_t=1.1x_{t-1}+0.3\tau_{t-1}-0.4x_{t-2}+u_t\). Un rezago del crecimiento requiere dos rezagos de los niveles. La matriz compañera sigue el orden de `eqtags` y la transición completa el de `var`. En modelos de tendencia, Dynare aplica por omisión el filtro `dd` a la matriz compañera integrada. Volver a diferenciar las columnas cambiaría el pronóstico.

**Verifique las fechas de manera independiente.** Sin ajustes rezagados de `z`, el primer pronóstico utiliza \(H\). Cada horizonte adicional recibe un factor \(b(1-k)=0.64\). Cambiar sólo `m` conserva las ponderaciones del pronóstico y modifica la respuesta agregada.

```python
H = trend.companion.to_numpy()
forecast = sum(.2 * .64**j * np.linalg.matrix_power(H, j+1)[0] for j in range(150))
np.testing.assert_allclose(trend.weights.iloc[0], forecast, atol=1e-13)
other_share = read_pac(trend_source, params={"m": .85})
np.testing.assert_allclose(other_share.weights, trend.weights)
np.testing.assert_allclose(other_share.impact.loc["z", "e"], .15)
```

**Pruebe un archivo original.** Descomprima el directorio `tests/pac` de Dynare 7.2 junto al directorio `examples` utilizado antes. La siguiente solicitud estructural deja sin ejecutar la generación de una muestra artificial. La ejecución completa se detiene al llegar a esas instrucciones.

```python
upstream = Path("dynare-7.2/tests/pac/trend-component-1/example1.mod")
if upstream.is_file():
    study = pm.dynare.theoretical(upstream)
    assert study.solution.weights.shape == (1, 12)
    assert study.solution.inspection.issues[0].code == "PAC_SCRIPT"
    print(study.solution.weights, study.omissions, sep="\n")
```

El lector acepta un sistema de tendencia con etiquetas, caminatas aleatorias sin deriva, correcciones rezagadas, primeras o segundas diferencias y logaritmos consistentes. La regla óptima puede combinarse con una regla complementaria y controles afines. Los resultados separan las ponderaciones del pronóstico de los coeficientes agregados. Para estimar la ecuación, proporcione los niveles observados, incluidas las tendencias, a `fit` o a una llamada explícita a `pac.estimate.nls`. La estimación mantiene fijos los parámetros del pronóstico y la fracción de agentes que optimizan. No deduce una tendencia latente a partir de la variable dependiente.

Las metas compuestas siguen disponibles para los VAR. Quedan fuera las mezclas de agentes con corrección por crecimiento, las expectativas consistentes con el modelo y la estimación conjunta del sistema de pronóstico. El programa opcional `tools/reference_validation/compare_dynare_pac_trends.py` compara los coeficientes de pronóstico y transición con Dynare 7.2 en los bloques estructurales revisados e informa por separado la comprobación analítica del caso sin rezagos de ajuste.

## Uso desde la terminal

Para el archivo original de tendencia, ejecute `puremacro-dynare execute example1.mod --theoretical --outdir results`. Consulte las operaciones omitidas en `command_summary.json`. Compare `weights.csv` con la fórmula de pronóstico. Las columnas de `transition.csv` muestran las respuestas a los rezagos y las de `impact.csv` los efectos contemporáneos de las innovaciones. También se exportan `companion.csv`, `intercept.csv`, `shock_covariance.csv` y `growth_corrections.csv`. Si el modelo no incluye una corrección por crecimiento, el último archivo contiene solo el encabezado.

Para ejecutar el ejercicio de 60 trimestres desde la terminal, conserve la copia con la fecha final de 2019Q4 y escriba `observed.to_csv('panel.csv')`. La primera columna debe tener fechas como `2004Q2`. Ejecute `puremacro-dynare execute observed.mod --data panel.csv --outdir results`. El archivo `covariance.csv` contiene la matriz de covarianza robusta. Revise las fechas de `residuals.csv`. Una fila sin fecha o un trimestre faltante en la muestra requerida detiene la estimación.

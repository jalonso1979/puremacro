> 🇬🇧 [English](../dynare_commitment.md) · 🇪🇸 Español

# Política monetaria con compromiso

[Descargar el cuaderno](tutorials/dynare_commitment.ipynb)

Un planificador elige un instrumento de política sujeto a las condiciones de equilibrio del sector privado. Cuando éstas incluyen expectativas, el planificador hereda compromisos de fechas anteriores. ¿Cómo afectan la respuesta ante un choque?

## Verificar las fechas de los multiplicadores

La ecuación privada relaciona la brecha del producto de hoy con su rezago, su valor esperado para mañana y el instrumento. El planificador penaliza la variación de la brecha y del instrumento. Omitir una ecuación de política deja libre un instrumento.

```python
import numpy as np
from puremacro.dsge import read_commitment

source = """
var x i;
varexo u;
parameters b a q;
b=.95; a=.4; q=.2;
model;
 x=a*x(-1)+q*x(+1)+i+u;
end;
shocks; var u=.04; end;
planner_objective -(x^2+2*i^2)/2;
ramsey_model(instruments=(i), planner_discount=b);
stoch_simul(order=1,irf=12) x i;
evaluate_planner_objective;
"""
plan = read_commitment(source)
print(plan.policy)
print(plan.irfs["i_u"][:3])
```

Escriba la restricción privada como el lado izquierdo menos el derecho y súmela a la utilidad con el multiplicador \(m_t\). La condición de optimalidad del instrumento implica \(m_t=-2i_t\). En la condición de la brecha también intervienen la expectativa de ayer y el rezago de mañana.

\[
  -x_t + m_t - (q/b)m_{t-1} - ab E_t m_{t+1} = 0.
\]

```python
x, i = plan.irfs["x_u"], plan.irfs["i_u"]
m = -2*i
residual = -x[:-1] + m[:-1] - (.2/.95)*np.r_[0., m[:-2]] - .4*.95*m[1:]
np.testing.assert_allclose(residual, 0., atol=1e-12)
```

El primer dato mide el impacto. La desviación estándar del choque es 0.2 y la desviación inicial del multiplicador es cero. Cada columna de `plan.policy` corresponde a un estado rezagado. Las filas incluyen el instrumento y los multiplicadores. Las columnas de `plan.impact` corresponden a innovaciones unitarias. Las respuestas al impulso usan una factorización de Cholesky en el orden de declaración de los choques.

## Seguir el orden de los comandos

Vuelva a usar el modelo de `source` anterior. El primer programa sólo pide resultados analíticos. El segundo también pide una muestra. Inspecciónelo antes de elegir la ruta teórica.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import puremacro as pm

with TemporaryDirectory() as folder:
    path = Path(folder) / "commitment.mod"
    path.write_text(source)
    run = pm.dynare(path)
    policy, simulation, welfare = run.invocations
    assert welfare.command == "evaluate_planner_objective"
    assert simulation.result.simulated_moments is None
    print(simulation.selected_result.theoretical_moments.covariance)
    print(welfare.result["unconditional"], welfare.result["conditional"])

    path.write_text(source.replace("irf=12", "irf=12,periods=500"))
    report = pm.dynare.inspect(path)
    assert report.issues[0].code == "COMMITMENT_SAMPLE"
    theory = pm.dynare.theoretical(path)
    assert theory.requested_periods == 500
    assert theory.results.invocations[1].effective_options["periods"] == 0
    print(theory.omissions)
```

Cada comando registra la línea de origen, las variables solicitadas, las opciones explícitas y las que se usaron. La regla de decisión completa conserva todos los multiplicadores rezagados. Los resultados seleccionados muestran las variables indicadas después de `stoch_simul`. Los momentos de primer orden incluyen covarianza, correlaciones hasta el quinto rezago y la descomposición de varianza por choque. Si la varianza absoluta de una variable es menor o igual a `1e-12`, las tablas de correlaciones usan el umbral de presentación de Dynare y muestran valores faltantes. PureMacro también omite las proporciones de varianza para esas variables para evitar resultados dominados por el ruido numérico. Las covarianzas y las respuestas al impulso conservan su precisión original. Un horizonte de cero no produce respuestas al impulso.

Cuando el archivo pide `evaluate_planner_objective`, el resultado incluye el bienestar descontado incondicional en `unconditional` y dos valores condicionales, `steady_initial_multiplier` y `zero_initial_multiplier`. Para estos dos valores el estado privado se mantiene en su nivel estacionario y sólo cambian los compromisos heredados. La solución ofrece los mismos valores en `planner_objective_value`. Si falta el comando, la secuencia no incluye una entrada de evaluación.

## Resolver un ejemplo no lineal

Considere \(x=\exp(i)+u\) con utilidad por periodo \(\log(x)-i^2/2\). Con un choque nulo, la sustitución da \(i-i^2/2\), de modo que el instrumento óptimo es uno. Inicie la búsqueda en cero.

```python
problem = """
var x i;
varexo u;
model; x=exp(i)+u; end;
steady_state_model; x=exp(i); end;
initval; i=0; end;
shocks; var u; stderr .2; end;
planner_objective log(x)-i^2/2;
ramsey_model(instruments=(i), planner_discount=.9);
stoch_simul(order=1,irf=3) i;
"""
solution = read_commitment(problem)
np.testing.assert_allclose(solution.steady[["x", "i"]], [np.e, 1.])
np.testing.assert_allclose(solution.irfs["i_u"][0], -.2/np.e)
print(solution.max_steady_residual, solution.max_policy_residual)
```

La fórmula del estado estacionario condicional proporciona un punto de partida. El algoritmo determina simultáneamente los niveles privados, los instrumentos y los multiplicadores. Diferencia las condiciones de primer orden no lineales, incluida la curvatura de las restricciones ponderada por los multiplicadores de estado estacionario. Una descomposición de Schur generalizada resuelve la regla local. Los residuos verifican las condiciones de primer orden y las ecuaciones linealizadas. Estas pruebas no garantizan un máximo global del bienestar.

## Comparar los dos ejemplos neokeynesianos

Pase a `read_commitment(path)` cualquiera de los dos archivos originales de Dynare 7.2 en `examples/optimal_policy/`. La rama predeterminada de `nk_ramsey_osr.mod` define el estado estacionario condicional dentro del archivo. El modelo `nk_ramsey_steady_file.mod` usa el archivo auxiliar `_steadystate.m`. Mantenga ambos en el mismo directorio. El lector reconoce las transferencias de parámetros, instrumentos y resultados que rodean las asignaciones escalares. No ejecuta un intérprete externo.

Ambos archivos solicitan 500 periodos simulados. La ejecución completa se detiene con `COMMITMENT_SAMPLE`. Use `pm.dynare.theoretical(path)` para obtener las líneas de origen, los momentos analíticos y el bienestar. La solicitud original queda en `results.invocations[1].explicit_options`. Con la opción `Estimation_under_Ramsey=1`, la ruta teórica también indica que omite la exportación `datatomfile` y las instrucciones de estimación posteriores. No se exporta ninguna muestra ni se estima el modelo. El lector teórico registra `requested_periods=500` y no genera observaciones. Para la validación independiente, se cambió únicamente `periods=500` a `periods=0` en copias separadas para Dynare 7.2. Cada comparación abarcó los 12 niveles privados, los 11 multiplicadores, 120 respuestas al impulso y tres medidas de bienestar de primer orden. Las diferencias absolutas máximas fueron inferiores a \(8\times10^{-15}\) en niveles y multiplicadores, \(9\times10^{-17}\) en respuestas y \(8\times10^{-15}\) en bienestar.

La utilidad por periodo `planner_objective` es aproximadamente −0.511572. El valor descontado `steady_value` es −51.157178. A primer orden equivale al bienestar incondicional y al condicional con multiplicadores iniciales de estado estacionario. Al fijar en cero los multiplicadores heredados se obtiene `zero_multiplier_value` de −51.128743. Para eliminar la distorsión monopólica en el primer ejemplo, use `defines={"Efficent_steady_state": 1}`, conservando la ortografía del archivo. Ambos valores coinciden entonces en −50.

Para repetir la comparación desde el repositorio, asigne a `DYNARE_72_EXAMPLES` la ruta del directorio de ejemplos originales y ejecute `python -m pytest -m reference tests/test_dsge/test_dynare_commitment.py`. La prueba comprueba las huellas de los archivos antes de comparar con `tests/fixtures/dynare_commitment.json`.

Para generar una comparación nueva, asigne a `DYNARE_MATLAB` la ruta al directorio `matlab` de Dynare 7.2 y verifique que `octave-cli` esté disponible en la ruta de ejecutables. Desde la raíz del repositorio ejecute el siguiente comando.

```bash
PYTHONPATH=. python tools/reference_validation/compare_dynare_commitment.py \
  "$DYNARE_72_EXAMPLES" --matlab "$DYNARE_MATLAB" --out commitment.json
```

El programa verifica las huellas de ambos archivos originales, la rutina de estado estacionario condicional y las dos copias con cero periodos. Dynare ejecuta únicamente las copias analíticas revisadas en directorios temporales. La comparación lee los niveles de la solución en `oo_.dr.ys`. Además de los 23 niveles y multiplicadores, las 120 respuestas y los tres valores de bienestar por programa, verifica seis medias, 36 entradas de covarianza y 80 correlaciones con rezagos. La inflación anualizada y el logaritmo de las horas se estabilizan por completo, de modo que sus correlaciones son indefinidas y se excluyen. El error máximo entre las correlaciones con rezagos definidas fue inferior a \(2\times10^{-14}\).

Use un solo `stoch_simul` de primer orden, instrumentos explícitos, un factor de descuento estrictamente entre cero y uno, restricciones diferenciables y un objetivo del periodo actual. El sistema ampliado admite un adelanto, un rezago e innovaciones contemporáneas con covarianza definida positiva. El lector rechaza estimación, código externo arbitrario, órdenes superiores y otras ramas de política.

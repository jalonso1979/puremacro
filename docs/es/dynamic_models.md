> 🇬🇧 [English](../dynamic_models.md) · 🇪🇸 Español

# Cómo resolver modelos dinámicos complejos

Empiece en el capítulo 1 si es su primer curso de programación dinámica. Si usa Dynare, empiece por el [programa DSGE](dsge_language.md) y continúe con los capítulos 5, 6 y 12. Los capítulos 3, 7 y 9 siguen a un hogar desde el ahorro hasta la transmisión monetaria. Los capítulos 10 y 11 van de los datos al contrafactual. Cada cuaderno es autónomo. Las ampliaciones A a C profundizan en la precisión numérica y los ejercicios D a X usan la versión de desarrollo.

En la versión de desarrollo se puede [resolver y diferenciar el estado estacionario de Dynare](equilibrium_linearization.md) o [escribir una regla impositiva con rezagos en una economía de hogares](dp_economy.md).

| Capítulo | Investigación | Ejecución |
|---|---|---|
| [De Dynare a Python](dynare_migration.md) | Inspeccione el archivo y ajuste 47 respuestas empíricas a un choque fiscal. | [Cuaderno](tutorials/dynare_migration.ipynb) |
| [Archivos originales de Dynare](dynare_examples.md) | Elija el procedimiento e identifique las instrucciones omitidas. | [Cuaderno](tutorials/dynare_examples.ipynb) |
| [Verifique el informe de respuestas](dynare_reporting.md) | Compruebe el trimestre inicial, el cuadro y el PDF. | [Cuaderno](tutorials/dynare_reporting.ipynb) |
| [Tres estudios de respuestas fiscales](dynare_irf_studies.md) | Ajuste varios objetivos fiscales en orden. | [Cuaderno](tutorials/dynare_irf_studies.ipynb) |
| [Costos de ajuste de la inversión](dynare_pac.md) | Estime costos de ajuste con datos observados de EUA. | [Cuaderno](tutorials/dynare_pac.ipynb) |
| [Política de Ramsey con compromiso](dynare_commitment.md) | Verifique los multiplicadores, respuestas y bienestar. | [Cuaderno](tutorials/dynare_commitment.ipynb) |
| [Hogares heterogéneos](dynare_heterogeneity.md) | Evalúe las soluciones con horizonte finito. | [Cuaderno](tutorials/dynare_heterogeneity.ipynb) |
| [Economías en crecimiento](dynare_trends.md) | Elimine la tendencia del capital y compare sendas de crecimiento. | [Cuaderno](tutorials/dynare_trends.ipynb) |
| [Política monetaria](dynare_policy.md) | Compare la regla óptima y el compromiso. | [Cuaderno](tutorials/dynare_policy.ipynb) |
| [Anuncios de dividendos](dynare_native.md) | Ejecute un archivo de Dynare en Python y reconstruya las expectativas en cada fecha. | [Cuaderno](tutorials/dynare_native.ipynb) |
| [Use un modelo de Dynare](dynare_port.md) | Inspeccione un archivo .mod y localice las sustituciones del estado estacionario. | [Cuaderno](tutorials/dynare_port.ipynb) |
| [Métodos no lineales](dsge_methods.md) | Use perturbación, iteración temporal y proyección con el mismo archivo. | [Cuaderno](tutorials/dsge_methods.ipynb) |
| [Inversión irreversible](occbin_mod.md) | Estudie los límites de la inversión y la tasa de interés con sorpresas en distintas fechas. | [Cuaderno](tutorials/occbin_mod.ipynb) |
| [Una ecuación de Bellman](dp_unified.md) | Escriba el objetivo y resuelva el problema con tres algoritmos. | [Cuaderno](tutorials/dp_unified.ipynb) |
| [Compare métodos de solución](method_comparison.md) | Compruebe el tiempo de cómputo, la precisión y la convergencia. | [Cuaderno](tutorials/method_comparison.ipynb) |
| [Programa DSGE](dsge_language.md) | Calibre la regla de política, identifique los bloques y diagnostique la indeterminación. | [Cuaderno DSGE](tutorials/dsge_language.ipynb) |
| [1. Crecimiento y regla de ahorro](course_growth.md) | Compare dos algoritmos con el óptimo analítico. | [Cuaderno 1](tutorials/course_growth.ipynb) |
| [2. Riesgo persistente de productividad](course_stochastic.md) | Distinga la volatilidad de la frecuencia de años malos. | [Cuaderno 2](tutorials/course_stochastic.ipynb) |
| [3. Consumo y ahorro](course_consumption.md) | Compare EGM con búsqueda exhaustiva en el límite de endeudamiento. | [Cuaderno 3](tutorials/course_consumption.ipynb) |
| [4. Capacitación y búsqueda de empleo](dp_categorical.md) | Combine decisiones discretas, esfuerzo y transiciones laborales. | [Cuaderno 4](tutorials/dp_categorical.ipynb) |
| [5. Ciclos económicos reales](course_rbc.md) | Contraste una solución local con una trayectoria de Dynare. | [Cuaderno 5](tutorials/course_rbc.ipynb) |
| [6. Cierre y reapertura](dsge_adaptive.md) | Localice una restricción activa y evalúe dos mallas adaptativas. | [Cuaderno 6](tutorials/dsge_adaptive.ipynb) |
| [7. Hogares heterogéneos en equilibrio](dp_ha.md) | Equilibre el mercado de capital o de bonos y siga una recesión de productividad. | [Cuaderno 7](tutorials/dp_ha.ipynb) |
| [8. Reforma de pensiones](olg_reform.md) | Separe los efectos de precios y el bienestar por cohorte al recortar pensiones. | [Cuaderno 8](tutorials/olg_reform.ipynb) |
| [9. Política monetaria en HANK](course_hank.md) | Verifique respuestas no lineales, el mercado de bienes y los límites de activos. | [Cuaderno 9](tutorials/course_hank.ipynb) |
| [10. Estimación de un programa dinámico](dp_estimation.md) | Ajuste historias laborales con momentos exactos, simulación e inferencia indirecta. | [Cuaderno 10](tutorials/dp_estimation.ipynb) |
| [11. Derivadas de equilibrio](dp_sensitivity.md) | Mida respuestas en cada equilibrio e identifique cambios de política. | [Cuaderno 11](tutorials/dp_sensitivity.ipynb) |
| [12. Aplicación de investigación con choques comunes](dsge_paths.md) | Compare trayectorias, fechas de activación y sensibilidad numérica. | [Cuaderno 12](tutorials/dsge_paths.ipynb) |
| [13. Decisiones de los hogares y equilibrio de mercado](dp_economy.md) | Escriba ecuaciones agregadas, equilibre el presupuesto público y mida quién gana. | [Cuaderno 13](tutorials/dp_economy.ipynb) |
| [A. De la perturbación a la política global](dsge_local_global.md) | Reutilice ecuaciones de Dynare en iteración temporal global. | [Cuaderno A](tutorials/dsge_local_global.ipynb) |
| [B. EGM con dos activos](dp_portfolio.md) | Evalúe errores de Euler de la cartera fuera de los nodos. | [Cuaderno B](tutorials/dp_portfolio.ipynb) |
| [C. Un modelo, cuatro métodos](methods_lab.md) | Mida el costo de una inversión mínima obligatoria. | [Cuaderno C](tutorials/methods_lab.ipynb) |

## Veintiún ejercicios de investigación en la versión de desarrollo

Para los ejercicios D a X use el código fuente que acompaña a estas páginas. Ejecute `python -m pip install -e . matplotlib jupyterlab` desde la raíz del repositorio en un entorno virtual independiente. Las instrucciones que siguen corresponden a los capítulos 1 a 13 y a los ejercicios A a C.

| Ejercicio | Investigación | Ejecución |
|---|---|---|
| [D. ¿Se conserva el signo de la ganancia de bienestar?](dp_robustness.md) | Identifique qué decisión numérica cambia la conclusión. | [Cuaderno D](tutorials/dp_robustness.ipynb) |
| [E. ¿Quién gana con las transferencias focalizadas?](dp_household_types.md) | Compare el bienestar ex ante y la fracción que gana entre tipos permanentes de hogar. | [Cuaderno E](tutorials/dp_household_types.ipynb) |
| [F. Smets y Wouters con datos de Estados Unidos](dynare_comparison.md) | Contraste pronósticos históricos y descomposiciones de choques con Dynare en dos muestras. | [Cuaderno F](tutorials/dynare_comparison.ipynb) |
| [G. Sorpresas monetarias y consumo](incidence_comparison.md) | Estime respuestas del consumo trimestral, examine el gasto declarado y analice un equilibrio HANK. | [Cuaderno G](tutorials/incidence_comparison.ipynb) |
| [H. Oferta laboral endógena](dp_labor.md) | ¿Cómo afecta el impuesto a la nómina a las horas trabajadas, el ahorro y la transferencia? | [Cuaderno H](tutorials/dp_labor.ipynb) |
| [I. Jacobianos de equilibrio](dp_jacobians.md) | Separe el efecto directo de los ajustes de precios y transferencias. Verifique las derivadas al resolver de nuevo. | [Cuaderno I](tutorials/dp_jacobians.ipynb) |
| [J. Equilibrio con dos activos](dp_two_asset_economy.md) | Calcule dos precios. Compruebe el equilibrio de los mercados y la precisión al refinar la malla. | [Cuaderno J](tutorials/dp_two_asset_economy.ipynb) |
| [K. Estimación desde Dynare](dynare_estimation_workflow.md) | Estime la persistencia de la inflación y compare la verosimilitud con Dynare. | [Cuaderno K](tutorials/dynare_estimation_workflow.ipynb) |
| [L. Liquidez de los hogares](household_liquidity.md) | Identifique qué familias cambian de quintil al incluir las cuentas de ahorro. | [Cuaderno L](tutorials/household_liquidity.ipynb) |
| [M. Noticias monetarias y consumo](monetary_events.md) | Distinga tipos de anuncios y cuantifique la incertidumbre de la respuesta del gasto. | [Cuaderno M](tutorials/monetary_events.ipynb) |
| [N. Transiciones HANK con dos activos](two_asset_transition.md) | Siga los efectos de anuncios en ambos mercados y compare grupos según su liquidez inicial. | [Cuaderno N](tutorials/two_asset_transition.ipynb) |
| [O. Pensiones y horas trabajadas](lifecycle.md) | Resuelva ahorro, horas y retiro conjuntamente. Revise los incentivos y el financiamiento. | [Cuaderno O](tutorials/lifecycle.ipynb) |
| [P. Moda posterior y evidencia del modelo](dynare_posterior.md) | Compare la aproximación de Laplace con Dynare y la integración determinista usando inflación observada. | [Cuaderno P](tutorials/dynare_posterior.ipynb) |
| [Q. Seguimiento de los mismos hogares](household_panel.md) | Siga a las familias del panel SCF de 2007 a 2009 y estudie qué revelan los saldos iniciales. | [Cuaderno Q](tutorials/household_panel.ipynb) |
| [R. Financiamiento de las pensiones](pension_budget.md) | Equilibre impuestos y herencias con prestaciones. Distinga entre raíces y saltos. | [Cuaderno R](tutorials/pension_budget.ipynb) |
| [S. Pensiones en equilibrio general](pension_ge.md) | Mida cómo cambia el bienestar al ajustar impuestos y precios de los factores. | [Cuaderno S](tutorials/pension_ge.ipynb) |
| [T. Pronósticos estructurales](structural_posterior.md) | Estime un modelo monetario de tres ecuaciones y evalúe los pronósticos conjuntos de 40 trimestres. | [Cuaderno T](tutorials/structural_posterior.ipynb) |
| [U. Cohortes durante una reforma](pension_transition.md) | Calcule quién gana y quién pierde al cambiar las pensiones con activos y derechos previos. | [Cuaderno U](tutorials/pension_transition.ipynb) |
| [V. Distribución de la riqueza en EE. UU.](ha_estimation.md) | Estime dos parámetros con la SCF y la PWT. Evalúe la predicción del 1 % más rico. | [Cuaderno V](tutorials/ha_estimation.ipynb) |
| [W. Ahorro continuo y pensiones](pension_refinement.md) | Evalúe si las conclusiones por cohorte se mantienen al refinar la malla. | [Cuaderno W](tutorials/pension_refinement.ipynb) |
| [X. Paciencia y riesgo empresarial](business_risk.md) | Infiera la composición de los hogares y evalúe la concentración del patrimonio. | [Cuaderno X](tutorials/business_risk.ipynb) |

**Primera instalación**. [Valide una política desde el paquete instalado](model_validation.md) y aprenda a interpretar un fallo antes de ampliar la malla.

[Explore 21 reformas del impuesto a la nómina](../assets/redistribution.html#es) en el experimento interactivo del capítulo 13. Compare la fecha del anuncio con la fecha en que el impuesto alcanza su nuevo nivel.

## Ejecute la primera comparación

Instale PureMacro en un entorno virtual con Python 3.11 o posterior. Use el mismo entorno en Jupyter. Los ejemplos incluyen los modelos y se ejecutan en Python sin instalar Dynare por separado. Ejecute cada cuaderno desde el principio con un núcleo nuevo.

```bash
python -m pip install puremacro==7.1.0 matplotlib jupyterlab
python -m jupyter lab
```

¿Cómo comprobar una solución estacionaria sin conocer la función de valor ni la política correctas? Resuelva el mismo problema con dos métodos de iteración y verifique después los flujos de población.

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

text = files("puremacro.dp").joinpath("_examples/training.mod").read_text()
fast = dp.solve_mod(text, method="policy_iteration")
slow = dp.solve_mod(text, method="vfi")
np.testing.assert_allclose(fast.V, slow.V, rtol=0, atol=2e-8)
mu = fast.distribution.ravel()
np.testing.assert_allclose(mu @ fast.raw.transition, mu, atol=1e-10)
print(fast.aggregates)
```

Se obtiene un desempleo de 15.17% y una participación en capacitación de 39.26%. Ambos métodos comparten la especificación y podrían reproducir el mismo error de temporalidad. El capítulo 4 también deriva el esfuerzo óptimo por separado.

## Una interfaz para distintos experimentos económicos

Use `pm.load(path)` para consultar la familia del modelo con `.kind`. Cambie parámetros al cargar el archivo. Si lo edita, cárguelo de nuevo. El algoritmo lee las declaraciones de cada ejemplo. Para un archivo de Dynare por sí solo, `solve` genera una aproximación local. Un archivo `.pm` asociado aporta las decisiones económicas que requiere `compare`.

```python
import puremacro as pm
from importlib.resources import files

examples = files("puremacro.dp").joinpath("_examples")
growth = pm.load(examples.joinpath("stochastic_growth.mod"))
print(growth.kind, growth.solve().aggregates)
capacity = files("puremacro.dsge").joinpath("_references/recursive_capacity.pm")
paths = pm.load(capacity).compare(shocks={"e": -.14}, periods=4, audit_tol=.003)
print(paths.levels.round(5))
```

La regla de primer orden pide capacidad negativa. La regla global cierra la empresa al impacto. En modo automático, una condición de complementariedad selecciona refinamiento adaptativo. Para modelos suaves se usa por defecto una aproximación de Chebyshev. La prueba predeterminada incluye 192 puntos deterministas de Halton y centros de las caras. Proporcione sus propios `points` en una investigación.

```python
jobs = pm.load(examples.joinpath("job_flows.mod"))
moments = jobs.solve().aggregates
fit = jobs.estimate(targets={k: moments[k] for k in ("U", "Senior", "Hires")},
                    bounds={"find": (.35, .70), "sep": (.07, .17)})
print(fit.params)
```

Este ejercicio de recuperación debe dar 0.55 y 0.12. Para observaciones use `data=tabla` en lugar de `targets`. Las columnas deben corresponder a los momentos nombrados. Sus medias se convierten en objetivos. Para cuantificar la incertidumbre en un panel, proporcione la matriz de covarianza de los estimadores que contemple la dependencia. El [capítulo 10](dp_estimation.md) construye los momentos con historias laborales y distingue el error muestral del error de simulación.

Desde el repositorio puede inspeccionar una economía y estimar a partir de un diseño JSON. Para el ejemplo de capacidad use un CSV de estados con encabezados `k(-1),a` y otro de innovaciones con encabezado `e`. Cada fila de choques representa un periodo.

```bash
puremacro-dp puremacro/dp/_examples/aiyagari.mod --explain
puremacro-dp puremacro/dp/_examples/job_flows.mod --fit design.json
puremacro-dynare local-global puremacro/dsge/_references/recursive_capacity.pm \
  --points states.csv --innovations shocks.csv --adaptive auto \
  --audit-tol .003 --project-bounds --format json
```

```json
{"targets":{"U":0.17,"Hires":0.094},"bounds":{"find":[0.35,0.70],"sep":[0.07,0.17]}}
```

Guarde el bloque JSON como `design.json`. Con estos objetivos ilustrativos la tasa de separación alcanza su cota superior de 0.17 y el ajuste deja una brecha en las contrataciones. Compruebe las unidades y las cotas antes de interpretar el resultado. El rango completo de la matriz de derivadas por sí solo no garantiza un óptimo interior.

## ¿Qué archivo conviene escribir?

- **Los precios y las transferencias se ajustan simultáneamente.** Use [ecuaciones de mercado](dp_economy.md) para un hogar con un activo y reglas fiscales propias. Para trayectorias de productividad o dotaciones vea las [transiciones de Aiyagari y Huggett](dp_ha.md).
- **Conozco el objetivo del hogar.** Declare el pago, las restricciones y la secuencia de decisiones en un [archivo de programación dinámica](dp_modfiles.md) y ejecute `dp.solve_mod`. En Python puede usar [dp.Model](dp.md). `choose assets(+1)` es una decisión. `job(+1) ~ categorical(...)` es un sorteo condicional a esa decisión.
- **Necesito financiar una reforma de pensiones.** Use `dp.solve_olg` con los [bloques específicos de generaciones traslapadas](olg_reform.md) para la economía de utilidad logarítmica admitida. Un hogar de vida finita toma los precios como dados. Una reforma también requiere impuestos, precios, cohortes existentes y una economía terminal.
- **Ya tengo las ecuaciones de equilibrio.** Empiece con el [lector de Dynare](dsge_mod_inspection.md) y verifique las [respuestas por nombre](dsge_parity_surface.md). Para iteración global, un [archivo recursivo complementario](dsge_recursive_mod.md) identifica estados heredados, observaciones, controles, dominios y cotas. Dynare recibe únicamente el `.mod` DSGE original. Los archivos de programación dinámica y de generaciones traslapadas usan lectores de PureMacro.
- **Necesito una derivada.** Seleccione explícitamente un equilibrio estacionario. Use [sensibilidades locales](dp_sensitivity.md) para cambios suaves dentro del mismo soporte. Vuelva a resolver una reforma grande y compare las decisiones en los extremos. Para choques agregados y una distribución cambiante consulte [HANK no lineal](hank_nonlinear.md).

## Antes de interpretar un resultado

1. **Compruebe el orden temporal y las unidades.** ¿Quién observó el choque? ¿Es 0.01 un punto porcentual o una variación proporcional? ¿La pensión se refiere al salario por unidad de eficiencia?
2. **Verifique una identidad económica.** Reproduzca una condición de primer orden, siga la masa en la matriz de transición o compruebe el presupuesto en cada fecha.
3. **Cambie la aproximación numérica.** Refine la malla de ahorro, amplíe el horizonte o evalúe residuos fuera de la malla. Conserve los puntos que incumplen la tolerancia.
4. **Explique el cambio.** Separe conducta y composición, compare precios fijos y endógenos y compruebe si la conclusión cambia al pasar a otro equilibrio o activarse una restricción.

> 🇬🇧 [English](../dynamic_models.md) · 🇪🇸 Español

# Cómo resolver modelos dinámicos complejos

Empiece en el capítulo 1 si es su primer curso de programación dinámica. Si usa Dynare, pruebe juntos los capítulos 5, 6 y 12. Los capítulos 3, 7 y 9 siguen a un hogar desde el ahorro hasta la transmisión monetaria. Los capítulos 10 y 11 van de los datos al contrafactual. Cada cuaderno es autónomo. Las tres ampliaciones profundizan en la precisión numérica.

| Capítulo | Investigación | Ejecución |
|---|---|---|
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

**Primera instalación**. [Valide una política desde el paquete instalado](model_validation.md) y aprenda a interpretar un fallo antes de ampliar la malla.

[Explore 21 reformas del impuesto a la nómina](../assets/redistribution.html#es) en el experimento interactivo del capítulo 13. Compare la fecha del anuncio con la fecha en que el impuesto alcanza su nuevo nivel.

## Ejecute la primera comparación

Instale PureMacro 7.1 o posterior en un entorno virtual con Python 3.11 o posterior. `-U` instala la versión más reciente, con sus correcciones. Use el mismo entorno en Jupyter. Los ejemplos incluyen los modelos y se ejecutan en Python sin instalar Dynare por separado. Ejecute cada cuaderno desde el principio con un núcleo nuevo.

```bash
python -m pip install -U "puremacro>=7.1" matplotlib jupyterlab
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

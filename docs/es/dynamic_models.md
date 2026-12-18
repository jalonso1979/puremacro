> 🇬🇧 [English](../dynamic_models.md) · 🇪🇸 Español

# Cómo resolver modelos dinámicos complejos

Empiece con una pregunta económica. Cada lección parte de una declaración del modelo, realiza un experimento de política e incluye una comprobación independiente. Las economías ilustrativas son pequeñas para identificar el supuesto que cambia la respuesta.

| Pregunta | Problema que resolverá | Descarga |
|---|---|---|
| [¿Por qué puede aumentar la movilidad si sube el costo de capacitarse?](dp_categorical.md) | Decisión discreta de capacitación, búsqueda continua, riesgo laboral y ahorro durante seis periodos. | [Cuaderno 1](tutorials/dp_categorical.ipynb) |
| [¿Quién gana con un recorte de pensiones?](olg_reform.md) | Jubilación, supervivencia y ahorro con generaciones traslapadas. Compare precios fijos, equilibrio de mercado y protección de las pensiones vigentes. | [Cuaderno 2](tutorials/olg_reform.ipynb) |
| [¿Cuándo falla una aproximación local?](dsge_local_global.md) | Reutilice ecuaciones de dos archivos de Dynare. Compare reglas de primer y segundo orden con una política global cerca del umbral de cierre. | [Cuaderno 3](tutorials/dsge_local_global.ipynb) |
| [¿Por qué puede bajar el impuesto si aumenta la prestación?](dp_sensitivity.md) | Diferencie tres equilibrios, separe conducta y composición poblacional, ajuste momentos y compare políticas. | [Cuaderno 4](tutorials/dp_sensitivity.ipynb) |

## Ejecute la primera comparación

Para esta versión en desarrollo instale el proyecto desde su raíz en un entorno virtual con Python 3.11 o posterior. Use el mismo entorno en Jupyter. Los ejemplos incluyen los modelos y se ejecutan en Python sin instalar Dynare por separado. Ejecute cada cuaderno desde el principio con un núcleo nuevo.

```bash
python -m pip install -e . matplotlib jupyterlab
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

Se obtiene un desempleo de 15.17% y una participación en capacitación de 39.26%. Ambos métodos comparten la especificación y podrían reproducir el mismo error de temporalidad. La lección 1 también deriva el esfuerzo óptimo por separado.

## ¿Qué archivo conviene escribir?

- **Conozco el objetivo del hogar.** Declare el pago, las restricciones y la secuencia de decisiones en un [archivo de programación dinámica](dp_modfiles.md) y ejecute `dp.solve_mod`. En Python puede usar [dp.Model](dp.md). `choose assets(+1)` es una decisión. `job(+1) ~ categorical(...)` es un sorteo condicional a esa decisión.
- **Necesito financiar una reforma de pensiones.** Use `dp.solve_olg` con los [bloques específicos de generaciones traslapadas](olg_reform.md) para la economía de utilidad logarítmica admitida. Un hogar de vida finita toma los precios como dados. Una reforma también requiere impuestos, precios, cohortes existentes y una economía terminal.
- **Ya tengo las ecuaciones de equilibrio.** Empiece con el [lector de Dynare](dsge_mod_inspection.md) y verifique las [respuestas por nombre](dsge_parity_surface.md). Para iteración global, un [archivo recursivo complementario](dsge_recursive_mod.md) identifica estados heredados, observaciones, controles, dominios y cotas. Dynare recibe únicamente el `.mod` DSGE original. Los archivos de programación dinámica y de generaciones traslapadas usan lectores de PureMacro.
- **Necesito una derivada.** Seleccione explícitamente un equilibrio estacionario. Use [sensibilidades locales](dp_sensitivity.md) para cambios suaves dentro del mismo soporte. Vuelva a resolver una reforma grande y compare las decisiones en los extremos. Para choques agregados y una distribución cambiante consulte [HANK no lineal](hank_nonlinear.md).

## Antes de interpretar un resultado

1. **Compruebe el orden temporal y las unidades.** ¿Quién observó el choque? ¿Es 0.01 un punto porcentual o una variación proporcional? ¿La pensión se refiere al salario por unidad de eficiencia?
2. **Verifique una identidad económica.** Reproduzca una condición de primer orden, siga la masa en la matriz de transición o compruebe el presupuesto en cada fecha.
3. **Cambie la aproximación numérica.** Refine la malla de ahorro, amplíe el horizonte o evalúe residuos fuera de la malla. Conserve los puntos que incumplen la tolerancia.
4. **Explique el cambio.** Separe conducta y composición, compare precios fijos y endógenos y compruebe si la conclusión cambia al pasar a otro equilibrio o activarse una restricción.

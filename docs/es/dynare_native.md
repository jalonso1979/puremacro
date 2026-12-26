> 🇬🇧 [English](../dynare_native.md) · 🇪🇸 Español

# ¿Cuándo cambia el precio ante un anuncio de dividendos?

[Descargar el cuaderno](tutorials/dynare_native.ipynb) · [Modelos dinámicos](dynamic_models.md)

Una empresa paga dividendos en el periodo 5. En el periodo 3 anuncia que pagará más de lo previsto. ¿Debe saltar el precio en la fecha del pago o en la del anuncio? Ejecute el programa `.mod` original con PureMacro 7.4.0 y reconstruya la información de los inversionistas en cada fecha.

## 1. Ejecute el archivo desde Python

Instale la biblioteca en un entorno local de Python. Para un archivo propio basta escribir `study = pm.dynare("mi_modelo.mod")`. Puede omitir la extensión. Conserve las rutas relativas de archivos incluidos y funciones auxiliares. El ejemplo viene con la biblioteca.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import inspect_mod

refs = files("puremacro.dsge").joinpath("_references")
source = refs.joinpath("dividend_news.mod")
print(source.read_text(encoding="utf8"))
report = inspect_mod(source, ordered=True)
assert report.exit_code == 0, report.summary()
study = pm.dynare(source)
print(study.commands_executed)
pf = study.perfect_foresight
assert pf.converged and pf.residual_norm < 1e-10
print(pf.path.round(4))
```

La inspección revisa la sintaxis y el orden de los comandos. `pm.dynare` ejecuta los cálculos en Python. `study.invocations` conserva las entradas y salidas de cada comando, incluso si se repite. Para trabajar por separado con las ecuaciones use `pm.load(source)`. La [guía para usuarios de Dynare](dynare_port.md) explica ambas opciones.

## 2. Reconstruya la información disponible

El precio satisface \(q_t=d_t+\beta E_t q_{t+1}\) con \(\beta=0.9\). La capacidad instalada se ajusta gradualmente según \(k_t=0.6k_{t-1}+0.4q_t\). Un dividendo permanente de uno implica un valor de diez. El plan inicial ya incorpora pagos de 1.2 en el periodo 5 y 1.4 en el periodo 8.

```python
initial = pm.dynare(source, defines={"NO_REVISIONS": 1}).perfect_foresight
assert tuple(pf.plans) == (1, 3, 6)
np.testing.assert_allclose(initial.path, pf.plans[1])
np.testing.assert_allclose(pf.path.loc[:2], initial.path.loc[:2])
for date, plan in pf.plans.items():
    print(date, plan.q.round(4).to_dict())
print(pf.terminal_levels)
```

`shocks(learnt_in=3)` indica la fecha del anuncio. Dentro del bloque, `periods 5` indica la fecha de pago y `add .3` aumenta el dividendo a 1.5. La sorpresa en el precio es \(0.3(0.9)^2=0.243\). En el periodo 6, `endval(learnt_in=6)` fija el dividendo en 1.1 para siempre. Esta revisión sustituye el pago previsto para el periodo 8. El nuevo precio terminal es once. La sorpresa es \(1-0.4(0.9)^2=0.676\).

## 3. Compruebe el razonamiento económico

Compare el precio realizado con el pronóstico del periodo anterior. Para verificar la ecuación de precios en la fecha 2, use el pronóstico de esa fecha. Sustituirlo por el precio realizado en la fecha 3 daría a los inversionistas información que aún desconocían.

```python
errors = pf.forecast_errors.q
print(errors.round(6))
np.testing.assert_allclose(errors.loc[[3, 6]], [.243, .676], atol=1e-12)
np.testing.assert_allclose(errors.drop([3, 6]), 0, atol=1e-12)
dividends = pf.path.q - .9 * pf.expected_next.q
np.testing.assert_allclose(dividends, [1]*4 + [1.5] + [1.1]*7, atol=1e-12)
np.testing.assert_allclose(pf.terminal_levels.q, [10, 10, 11])
ax = study.invocations[-1].result.plot(xlabel="t", ylabel="q, k")
pf.plans[1].q.plot(ax=ax, linestyle="--", label="q | t=1", legend=True)
```

El comando final `rplot q k` devuelve las columnas solicitadas. Desde la carpeta del proyecto, `puremacro-dynare execute dividend_news.mod --outdir results` genera una gráfica PNG y guarda los planes y los errores de pronóstico en CSV. Cada plan comienza en la fecha del anuncio y termina en el periodo 12. La condición de frontera de `terminal_levels` corresponde al periodo 13.

**Cambie el factor de descuento.** Con `params={"beta": .8}`, calcule la respuesta del precio en la fecha 3 antes de ejecutar la siguiente celda. ¿Produce otra sorpresa el pago en la fecha 5?

```python
alternative = pm.dynare(source, params={"beta": .8}).perfect_foresight
np.testing.assert_allclose(alternative.forecast_errors.q.loc[[3, 5]], [.3*.8**2, 0], atol=1e-12)
```

## 4. ¿Qué otros problemas puede resolver con la misma función?

Con inversión irreversible, [OccBin](occbin_mod.md) lee ecuaciones no lineales y aproxima cada régimen alrededor de un mismo estado estacionario. Revise los residuos de la aproximación y los de las ecuaciones originales. Para [estimación](dynare_estimation_workflow.md), use la serie histórica trimestral de inflación de los autores. El segundo ejemplo evalúa un vector fijo de parámetros y pronostica ocho trimestres.

```python
from puremacro.dsge import load_sw07_data

floor = pm.dynare(refs.joinpath("irreversible_growth.mod"))
print(floor.binding_periods, floor.max_residual, floor.max_nonlinear_residual)
assert floor.converged and floor.max_residual < 1e-12
observed = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
fit = pm.dynare(refs.joinpath("price_signal.mod"), data=observed).estimation
assert len(fit.observations) == 116 and len(fit.forecast_mean) == 8
print(fit.forecast_mean.infl)
```

El ejercicio de dividendos es un contrafactual determinista. El de inflación usa observaciones históricas. Para autorizar la lectura de un `datafile` existente, importe `Path` desde `pathlib` y especifique `data=Path("proyecto")`. La ruta del archivo CSV o MAT numérico se interpreta desde la carpeta del modelo y debe quedar dentro del directorio autorizado.

## 5. Límites de compatibilidad

- Use un solo `perfect_foresight_with_expectation_errors_setup(periods=...)` y el comando de solución correspondiente. Las fechas de los anuncios deben ser enteros positivos dentro del horizonte fijo. Indique un valor por fecha o intervalo. Use paréntesis para las expresiones aritméticas. `add` y `multiply` toman como referencia el plan anterior. En la fecha 1 indique niveles. El límite es de 100 000 fechas y cinco millones de entradas de variables y choques en los planes condicionales.
- Una revisión permanente vuelve a calcular el equilibrio terminal sin recalibrar parámetros estructurales. Conviene distinguir una revisión de un plan determinista de un operador de expectativas estocásticas. Las expresiones generales `EXPECTATION` y la fecha terminal móvil quedan fuera de esta implementación.
- Un archivo `nombre_steadystate.m` junto a `nombre.mod` permite usar una [calibración verificada](dynare_port.md), incluidos los sistemas pequeños y las plantillas de transferencia de parámetros y variables del ejemplo `nk_baseline` de Dynare. PureMacro traduce las expresiones reconocidas a operaciones de Python. Se excluyen los ciclos generales de MATLAB, el uso arbitrario de `eval`, los scripts y los comandos de manipulación del entorno de trabajo. No se invoca software externo de forma automática.
- El [manual de Dynare](https://www.dynare.org/manual/the-model-file.html) describe el lenguaje completo. Para cada proyecto inspeccione los comandos, revise los residuos y contraste los resultados económicos con referencias independientes.

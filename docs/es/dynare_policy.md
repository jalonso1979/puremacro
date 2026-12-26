> 🇬🇧 [English](../dynare_policy.md) · 🇪🇸 Español

# ¿Conviene compensar los desvíos pasados de la inflación?

[Descargar el cuaderno](tutorials/dynare_policy.ipynb) · [Modelos dinámicos](dynamic_models.md)

Compare una regla sencilla con la política de compromiso en una economía neokeynesiana. Los dos ejercicios usan la misma [sintaxis de Dynare](https://www.dynare.org/manual/the-model-file.html), las mismas ecuaciones privadas y el mismo choque de costos. Una sola opción del preprocesador cambia las promesas que puede hacer el banco central. Las respuestas se calculan a partir de las matrices de decisión, sin generar series aleatorias.

## 1. Elija el coeficiente de respuesta

Sean \(\pi_t\) la inflación y \(x_t\) la brecha del producto. Las empresas fijan precios según
\(\pi_t=\beta E_t\pi_{t+1}+\kappa x_t+u_t\), con \(u_t=\rho u_{t-1}+e_t\).
Con una regla sencilla el banco central solo puede elegir \(f\) en \(x_t=-f\pi_t\).
Su pérdida es \(\mathrm{Var}(\pi)+w\mathrm{Var}(x)\).

PureMacro incluye el archivo `policy_rules.mod`. El bloque `optim_weights` define la pérdida, `osr_params` identifica el coeficiente que se puede modificar y `osr` calcula el óptimo. La lista `pi x` que sigue al comando selecciona las series que se muestran. La pérdida sigue siendo la misma. Para un estudio propio, sustituya `source` por el nombre de su archivo.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

source = files("puremacro.dsge").joinpath("_references/policy_rules.mod")
print(source.read_text(encoding="utf-8"))
simple = pm.dynare(source)
rule = simple.osr
assert rule.converged
print(rule.optimal_params)
print(rule.variance_table)
print(rule.loss_initial, rule.loss_opt)
```

Una reacción más enérgica eleva la varianza de la brecha del producto y reduce la de la inflación. La pérdida óptima es aproximadamente 16 por ciento menor que la inicial. Un optimizador puede indicar convergencia incluso cuando la función objetivo es casi plana. Aquí podemos verificar el óptimo de manera analítica.

## 2. Compruebe la solución sin optimizar

Defina \(a=1-\beta\rho\). Por sustitución obtenemos \(\pi_t=u_t/(a+\kappa f)\). La pérdida estacionaria es
\[
L(f)=\frac{\sigma_e^2}{1-\rho^2}\frac{1+w f^2}{(a+\kappa f)^2}.
\]
Al derivar obtenemos \(f^*=\kappa/(w a)\). Compare tanto el coeficiente como la pérdida con los resultados numéricos.

```python
beta, rho, kappa, w = .99, .5, .15, .25
a = 1 - beta*rho
feedback = kappa/(w*a)
loss = .1**2/(1-rho**2)*(1+w*feedback**2)/(a+kappa*feedback)**2
np.testing.assert_allclose(rule.optimal_params["feedback"], feedback, rtol=2e-6)
np.testing.assert_allclose(rule.loss_opt, loss, rtol=1e-10)
print(feedback, loss)
```

El óptimo es aproximadamente 1.18812. Duplique el peso de la brecha del producto. Antes de resolver el modelo, anticipe cómo cambiará el coeficiente.

```python
alternative = pm.dynare(source, params={"weight": 2*w})
np.testing.assert_allclose(alternative.osr.optimal_params["feedback"], feedback/2, rtol=2e-6)
```

## 3. Permita el compromiso

La opción `RAMSEY` elimina la ecuación de la regla. El banco maximiza la suma descontada de `planner_objective`, una función cuadrática negativa. `ramsey_model` añade las condiciones de primer orden con multiplicadores de Lagrange para las restricciones privadas. `stoch_simul(order=1,...)` calcula respuestas alrededor de cero con multiplicadores iniciales iguales a cero.

```python
commit = pm.dynare(source, defines={"RAMSEY": 1})
print(commit.ramsey.planner_foc())
responses = commit.invocations[-1].selected_result.irfs
pi, x = responses["pi_e"], responses["x_e"]
print(pi.head(4), x.head(4))
print(simple.stoch_simul.irfs["pi_e"].head(4))
np.testing.assert_allclose(pi + (w/kappa)*(x-x.shift(fill_value=0)), 0, atol=1e-12)
```

La última línea verifica el criterio de compromiso
\(\pi_t+(w/\kappa)(x_t-x_{t-1})=0\).
Incluso después de disiparse el choque, las promesas sobre la brecha futura afectan las expectativas de hoy. Compare el signo de la inflación al cabo de unos trimestres. El banco puede comprometerse a una inflación inferior a la meta después del aumento inicial. Compare directamente las trayectorias. `rule.loss_opt` mide la pérdida estacionaria con una regla simple y la respuesta desde la fecha cero se condiciona a una sola innovación.

## 4. ¿Qué archivos se pueden usar directamente?

- Use `optim_weights` con pesos diagonales no negativos, `osr_params` y un solo comando final `osr` de primer orden. Puede anteponer un `stoch_simul` para la regla inicial o comandos de diagnóstico. Si declara `osr_params_bounds`, use `opt_algo=1` para una búsqueda con restricciones y elija un punto inicial factible. La implementación usa SLSQP de SciPy para esa opción y Nelder–Mead si omite `opt_algo` o elige `7`. Consulte el algoritmo empleado en `invocations[-1].effective_options["optimizer"]`. Quedan fuera de este subconjunto los demás optimizadores de Dynare, los objetivos de covarianzas y la optimización de utilidad de segundo orden.
- Para `ramsey_model` en ejecución ordenada, use `model(linear)` con desviaciones respecto de cero y menos ecuaciones que variables endógenas. Especifique un objetivo cuadrático cóncavo en las variables contemporáneas y un descuento numérico o paramétrico explícito. A continuación solo se permiten comandos `stoch_simul` de primer orden. Se excluyen el bienestar no lineal, los archivos de estado estacionario condicional, las listas explícitas de instrumentos y `evaluate_planner_objective`.
- Se contrastaron ambas opciones con Dynare 7.2 y Octave 11.3. En ocho fechas para la inflación y la brecha, las diferencias absolutas máximas fueron inferiores a `1.1e-7` con la regla óptima y `1.5e-16` bajo compromiso. La diferencia de pérdidas fue inferior a `6e-15`. La fecha 1 de Dynare corresponde aquí a `h=0`. El repositorio incluye `tools/reference_validation/export_dynare_policy_rules.py` y los valores de referencia. Estas cifras corresponden únicamente al ejercicio incluido.

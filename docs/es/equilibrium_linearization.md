> 🇬🇧 [English](../equilibrium_linearization.md) · 🇪🇸 Español

# Derivadas comunes del equilibrio

`puremacro.core.EquilibriumSystem` describe ecuaciones cuadradas de equilibrio
\(F(x,\theta)=0\). `linearize_equilibrium` conserva sus jacobianos locales
y resuelve \(F_x\,\partial x/\partial\theta=-F_\theta\).
Esta primera implementación usa matrices densas y un límite configurable del
número de estados. La [continuación de ramas](equilibrium_continuation.md)
reutiliza estas ecuaciones. Los conjuntos de confianza estadísticos siguen
siendo una extensión separada, todavía no implementada en esta API.

## Ecuaciones explícitas

```python
import numpy as np
from puremacro.core import EquilibriumSystem, linearize_equilibrium

system = EquilibriumSystem(
    residual=lambda x, p: np.array([2*x[0] + x[1] - p[0], x[1] - p[0]]),
    state_names=("capital", "price"),
    parameter_names=("technology",),
)
lin = linearize_equilibrium(system, [0., 1.], [1.], branch_id="benchmark")
result = lin.sensitivity()
assert result.valid
print(result.to_frame())  # derivadas: capital=0, price=1
```

Las funciones opcionales `state_jacobian(x, theta)` y
`parameter_jacobian(x, theta)` se contrastan con diferencias centrales de los
residuos. Por omisión, los jacobianos que faltan se calculan con estas
**derivadas numéricas**. Use `autodiff=True` para diferenciar ambos
bloques de forma automática.

`lin.jvp(v)` y `lin.vjp(w)` aplican \(F_x\) y \(F_x^T\).
`lin.solve(rhs)` y `lin.solve(rhs, transpose=True)` reutilizan una
factorización LU. Estas operaciones forman matrices densas. Las ecuaciones
se conservan en `lin.system.evaluate(x, theta)`.
Las funciones genéricas deben ser puras y siguen bajo control del usuario;
los adaptadores de modelos conservan copias de sus entradas numéricas.

## ¿Cómo afecta el ahorro al consumo de estado estacionario?

En una economía de Solow con depreciación total, el producto por trabajador
es \(y=A k^\alpha\), el capital de estado estacionario es \(k=s y\) y el
consumo es \(c=(1-s)y\). Una tasa de ahorro mayor reduce la fracción del
producto que se consume, pero eleva el producto de estado estacionario.
¿Qué efecto predomina?

```python
import numpy as np
from puremacro.core import EquilibriumSystem, linearize_equilibrium

def growth(x, p):
    k, c = x
    s, a, alpha = p
    y = a * k**alpha
    return np.stack((k - s*y, c - (1-s)*y))

system = EquilibriumSystem(growth, ("capital", "consumption"),
                           ("saving", "technology", "alpha"))
s, a, alpha = .25, 1., .36
k = (s*a)**(1/(1-alpha))
c = (1-s)*a*k**alpha
lin = linearize_equilibrium(system, [k, c], [s, a, alpha], autodiff=True)
assert lin.status == "regular", lin.reasons
dk, dc = lin.sensitivity_jvp([.01, 0., 0.])
gradient = lin.sensitivity_vjp([0., 1.])
assert np.isclose(dc, .01*gradient[0])
print(dc, gradient)
```

Con una tasa de ahorro de 25%, un punto porcentual adicional eleva el
consumo de estado estacionario en unas 0.00315 unidades por trabajador
según la aproximación de primer orden. El efecto marginal es cero cuando
\(s=\alpha\) y negativo por encima de ese valor. Este cálculo compara
estados estacionarios cercanos y deja abierta la trayectoria de transición.

Para \(D=-F_x^{-1}F_\theta\), `sensitivity_jvp(v)` calcula \(Dv\) y
`sensitivity_vjp(w)` calcula \(D^T w\) en unidades físicas. Cada operación
resuelve un solo sistema con los mismos factores LU y sin construir el
jacobiano completo `sensitivity().jacobian`. En el ejemplo, la segunda
operación da las derivadas del consumo respecto de los tres parámetros.
Sume por separado cualquier efecto directo de los parámetros en la función
objetivo. Ambos productos lanzan `ValueError` si fallan los diagnósticos.

`autodiff=True` requiere un residuo suave que conserve los números duales
mediante operaciones aritméticas o funciones como `np.exp`, `np.log` y
`np.stack`. Evite convertir a tipo flotante dentro de las ecuaciones y
omita ambas funciones de jacobianos explícitos. La fuente de ambas derivadas
es `forward_autodiff`. El método evalúa las ecuaciones por grupos de
direcciones y contrasta los resultados con la evaluación ordinaria y con
diferencias centrales independientes. Se mantienen las pruebas de cambio de
régimen y de condicionamiento. Las operaciones no admitidas lanzan una excepción.

## ¿Cómo cambia el capital con la paciencia en un archivo de Dynare?

En el modelo de crecimiento incluido, la ecuación de Euler determina el
ahorro durante la transición. Su reemplazo `[static]` impone
`k = alpha*beta*y` en el estado estacionario. Con depreciación completa e
innovaciones nulas, la solución es `k = (alpha*beta)^(1/(1-alpha))`. Esto
permite verificar por separado la respuesta al factor de descuento.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

growth = pm.load(files("puremacro.dsge").joinpath("_references/tagged_growth.mod"))
levels = growth.steady_state()
lin = growth.linearize_steady_state(parameters=["alpha", "beta"])
response = lin.sensitivity()
assert response.valid, response.reasons
print(response.to_frame())
dk = response.to_frame().loc["k", "beta"]
np.testing.assert_allclose(dk, levels["k"] / (.95 * (1 - .33)), rtol=1e-7)
```

Con la calibración del archivo el capital es 0.17706 y su derivada respecto
a beta es 0.27818. Subir beta de 0.95 a 0.96 aumenta el capital en unas
0.00278 unidades en la aproximación de primer orden. La derivada es local
a la rama del equilibrio alcanzada desde la conjetura inicial.

En un modelo cuadrado compatible de Dynare, `steady_state()` devuelve
un diccionario de niveles verificados. Acepta `guess`, `tol` y `exo_values`.
`linearize_steady_state` usa **innovaciones nulas**, diferencias centrales
de las ecuaciones estáticas y la solución de un sistema lineal implícito.
Elija parámetros de calibración independientes. Al perturbarlos se calculan
de nuevo las asignaciones de `steady_state_model`. Las demás asignaciones
de nivel superior se mantienen fijas. Revise `lin.status` antes de usar las
sensibilidades. Para ejecutar la secuencia de comandos use `pm.dynare(path)`.

Consulte las [convenciones temporales de Dynare](https://www.dynare.org/manual/the-model-file.html)
y el ejemplo de [ajuste gradual del impuesto](dp_economy.md#que-ocurre-si-el-impuesto-se-ajusta-gradualmente)
con hogares heterogéneos.

## Proyección del modelo de crecimiento

```python
from puremacro.vfi import CollocationProblem, linearize_projection

kss = (.36 * .96)**(1 / (1 - .36))
problem = CollocationProblem(
    domain=(.5*kss, 1.5*kss), orders=6, method="euler", beta=.96,
    params={"alpha": .36, "delta": 1., "sigma": 1.},
    options={"tol": 1e-12, "max_iter": 500},
)
solution = problem.solve()
lin = linearize_projection(solution, problem, parameters=("alpha", "beta"))
result = lin.sensitivity()
assert result.valid, result.reasons
policy_derivative = solution.basis.evaluate(kss) @ result.jacobian
```

Los estados son coeficientes de Chebyshev. La derivada de la política mantiene
fijos el estado de evaluación, la base y el dominio. Se admiten las ecuaciones
Euler incorporadas de una dimensión, `beta` y los parámetros declarados
`alpha`, `delta`, `sigma`/`gamma`, `z`/`A`. Se rechazan alias anulados por
su parámetro canónico. Bellman, funciones personalizadas, FEM y splines
requieren otro adaptador o ecuaciones explícitas. Se rechazan recortes físicos
de la política y continuación fuera del dominio en el punto inicial.

## Aiyagari continuo

```python
from puremacro.vfi import solve_aiyagari_continuous, linearize_aiyagari

equilibrium = solve_aiyagari_continuous(
    beta=.95, n_a=30, N_k=60, n_z=3,
    xtol=1e-11, egm_tol=1e-11, tol_ge=1e-6,
)
lin = linearize_aiyagari(equilibrium, parameters=("alpha", "beta", "gamma", "delta"))
result = lin.sensitivity()
assert result.valid, result.reasons
print(result.to_frame().loc[["interest_rate"]])
```

Las incógnitas son consumo en los nodos EGM, probabilidades del histograma y
tasa de interés de equilibrio, en ese orden. Las ecuaciones combinan el punto
fijo de Coleman, transporte estacionario con una ecuación sustituida por
normalización y equilibrio del mercado de capital. Al reconstruir matrices,
el orden es por filas: activos primero, ingreso después.

Se conserva la cadena de ingreso efectiva, incluidas cadenas personalizadas.
Se admiten `alpha`, `beta`, `gamma` y `delta`, con mallas y procesos de ingreso
fijos. La restricción de endeudamiento usa una extensión local del conjunto
activo: el ahorro es cero en nodos restringidos y su ecuación de consumo
impone el presupuesto. Los pasos de diferenciación comprueban el conjunto
activo, las celdas de interpolación y las celdas de la lotería del histograma.
Si el cambio persiste, no se entrega una derivada ordinaria. No se admiten
resultados genéricos de `continuous_stationary_equilibrium`.

Hay `(n_a + N_k) * n_z + 1` estados. El ejemplo tiene 271; las mallas por
defecto del solucionador exceden `max_states=1500`, el límite inicial del
linealizador. Aumentarlo exige considerar almacenamiento denso y costo cúbico
de factorización. Las mallas pequeñas verifican la API, no precisión económica
de la discretización ni escalabilidad a HANK.

## Diagnósticos y alcance

`state_scale`, `parameter_scale` y `residual_scale` son unidades positivas de
coordenadas y ecuaciones. El paso es `step * coordinate_scale`, con
`step=1e-5`, y puede reducirse ocho veces. Los valores singulares se calculan
sobre `diag(1/residual_scale) @ F_x @ diag(state_scale)`.
Al cambiar unidades, hay que ajustar las escalas; los diagnósticos de
condicionamiento dependen de ellas.

Las tolerancias iniciales son `residual_tol=1e-7`, `derivative_tol=1e-3`,
`singular_tol=1e-10` y `condition_limit=1e10`. Los motivos de rechazo incluyen
`not_equilibrium`, `regime_change`, `inconsistent_stencil`,
`derivative_mismatch`, `singular`, `ill_conditioned` y `linear_solve_failed`.
Las sensibilidades rechazadas contienen NaN y no se permite resolver el
sistema lineal rechazado. No hay regularización ni corrección implícita del
equilibrio. Entradas inválidas y excepciones del modelo se propagan; las
diferencias necesitan un entorno bilateral dentro del dominio declarado.

Los arreglos son copias de solo lectura. `snapshot_id` identifica por hash
datos numéricos, matrices y escalas, no código fuente. `branch_id` es una
etiqueta del usuario, no una certificación de ramas. Los pasos finitos y
residuos pequeños no prueban suavidad, unicidad, precisión de malla,
identificación estadística ni inferencia válida. Las
[API IFT especializadas](../vfi_analytic_gradients.md) conservan su comportamiento.

Los resultados ofrecen `summary`, `to_frame`/`to_dataframe`, `to_markdown`,
`to_latex`, `to_typst` y `plot(states=...)`. Los gráficos no llaman a `show` y
admiten como máximo 30 filas de estados.

Ejecute `python -m puremacro.examples.equilibrium_linearization --output /tmp/equilibrium-derivatives`
para generar CSV/JSON con sensibilidades de política, capital agregado y tasa
de interés, además de un caso singular. Las pruebas comparan soluciones
independientes en dos calibraciones de crecimiento y dos procesos de ingreso,
incluyendo toda la distribución Aiyagari y su derivada de masa total cero.

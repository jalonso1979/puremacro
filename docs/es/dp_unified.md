> 🇬🇧 [English](../dp_unified.md) · 🇪🇸 Español

# Un problema de ahorro, tres métodos de solución

[Descargar el cuaderno](tutorials/dp_unified.ipynb) · [Archivos de programación dinámica](dp_modfiles.md)

Un hogar empieza sin activos. ¿Cuánto debe ahorrar si su ingreso es alto hoy pero puede caer mañana? Escriba la ecuación de Bellman una vez y resuélvala de tres maneras. La matriz de transición describe una economía teórica. Cada esperanza es una suma ponderada sobre los dos ingresos posibles. El cálculo prescinde de historias simuladas.

## 1. Identifique las decisiones económicas

Abra el ejemplo incluido y revise la secuencia de decisiones antes de resolver.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro import dp

path = files("puremacro.dp").joinpath("_examples/bellman_saving.mod")
print(path.read_text(encoding="utf-8"))
print(dp.explain_mod(path))
household = pm.load(path)
household.diagnose().require()
```

El hogar observa sus activos `a` y su ingreso `z` antes de elegir su consumo `c`. El ingreso vale 0.7 o 1.3. Si hoy es alto, la probabilidad de recibir el ingreso bajo mañana es 0.25. Si hoy es bajo, esa probabilidad es 0.85. Cada fila corresponde al ingreso de hoy y cada columna al de mañana.

```text
bellman(name='Saving against an income loss');
    choose c for a(+1);
    # cash=(1+r)*a+z;
    value V(a,z) = maximize crra(c,gamma) + beta*expect(V(a(+1),z(+1)));
end;
transitions;
    a(+1)=cash-c;
end;
constraints; c>0; end;
```

El compilador despeja `c` de la transición y obtiene `c = cash - a(+1)`. La malla empieza en cero e impide el endeudamiento. Al evaluar cada elección, el método suma la utilidad de hoy y el valor esperado de mañana descontado una sola vez. La continuación enumera todos los estados y choques futuros en el orden de declaración. Si escribe `z` en lugar de `z(+1)` en esa expresión, el compilador señala el error.

El bloque `bellman` es una extensión de PureMacro para programas dinámicos. Conserve la sintaxis original de los [modelos de Dynare](dsge_language.md) en sus archivos `.mod`. Ambos tipos de archivo comparten convenciones como `^`, `#` y `(+1)`. En este problema los activos de hoy están predeterminados y `a(+1)` es la decisión de ahorro de hoy.

## 2. Cambie de método sin cambiar las ecuaciones

```python
solutions = {}
for method in ("vfi", "policy_iteration", "egm"):
    household.diagnose(method=method).require()
    s = household.solve(method=method)
    solutions[method] = s
    np.testing.assert_allclose(s.policy("c+a(+1)"), s.policy("cash"))
    print(method, s.policy("a(+1)")[0], s.mean("a"), s.mean("c"))

grid = solutions["policy_iteration"]
egm = solutions["egm"]
np.testing.assert_array_equal(grid.policy("a(+1)"), solutions["vfi"].policy("a(+1)"))
np.testing.assert_allclose(grid.V, solutions["vfi"].V, atol=1e-7, rtol=0)
```

La iteración de la función de valor (VFI) y la iteración de políticas maximizan sobre los mismos 121 niveles de activos. En este ejemplo eligen políticas idénticas. El método de la malla endógena (EGM) permite elegir entre los nodos. Cuando el hogar empieza sin activos y su ingreso es bajo, EGM indica que consume las 0.7 unidades. Si su ingreso es alto, ahorra cerca de 0.3194 y consume 0.9806.

Verifique el presupuesto estacionario por separado. Las probabilidades invariantes de los ingresos bajo y alto son 0.625 y 0.375. En el estado estacionario los activos medios de mañana coinciden con los de hoy. El consumo medio debe igualar el ingreso medio más los intereses sobre los activos medios.

```python
income = .625*.7 + .375*1.3
for s in solutions.values():
    np.testing.assert_allclose(s.mean("c"), income + .02*s.mean("a"), atol=1e-9, rtol=0)
```

## 3. Verifique la condición de Euler entre los nodos

Una unidad adicional de ahorro cuesta utilidad marginal hoy y proporciona un rendimiento esperado descontado mañana. Para una decisión interior, el error con signo es

\[
g = \frac{\beta E_t[(1+r_{t+1})u'(c_{t+1})]}{u'(c_t)} - 1 .
\]

Si el ahorro es cero, el hogar solo puede aumentarlo. Un error no positivo satisface la desigualdad. En el límite superior basta un error no negativo. `euler_residuals` devuelve cero cuando se cumple la desigualdad correspondiente. El método interpola el consumo y el ahorro de hoy en los activos solicitados. Después interpola la utilidad marginal de mañana en el nivel de ahorro elegido para cada ingreso posible.

```python
points = np.linspace(0., 20., 401)
for method, s in solutions.items():
    errors = s.euler_residuals(points)
    i, j = np.unravel_index(np.argmax(abs(errors)), errors.shape)
    print(method, abs(errors[i, j]), points[i], s.grids["z"][j])

fine = pm.load(path, params={"nodes": 241}).solve(method="egm")
for s in (egm, fine):
    print(len(s.grids["a"]), s.mean("a"), abs(s.euler_residuals(points)).max())
assert abs(fine.euler_residuals(points)).max() < 1e-4
```

En los mismos 401 puntos de evaluación, el error absoluto máximo de EGM cae de 0.00186 a 0.0000714. Con 121 nodos, el error de ambos métodos de malla es cercano a 0.269. Ambos resuelven una maximización discreta, por lo que la condición continua de Euler mide otra fuente de error. Aun con errores pequeños, el límite superior artificial podría restringir el ahorro. Inspeccione la política en el extremo superior de la malla y amplíelo si es necesario.

## 4. Identifique los límites de la sintaxis

La forma explícita `value` supone un problema estacionario en tiempo discreto, un parámetro escalar de descuento estrictamente entre cero y uno y una sola esperanza del valor futuro al final de la expresión. Use la forma breve `maximize` para horizontes finitos y choques de preferencias. `choose u for x(+1)` exige una transición determinista de la forma `x(+1) = recursos - u` o `recursos + u`. Los recursos pueden depender de estados y choques actuales y de acciones discretas ordinarias. Deben ser independientes de los controles que se despejan.

La verificación de Euler se aplica al ahorro estacionario con un activo, presupuesto afín, utilidad creciente y estrictamente cóncava, consumo positivo y ninguna decisión adicional. Los métodos de malla admiten restricciones de recursos no lineales. En tiempo continuo se especifican la deriva, el control y la tasa de descuento para resolver la ecuación HJB. Consulte la [guía de archivos de programación dinámica](dp_modfiles.md).

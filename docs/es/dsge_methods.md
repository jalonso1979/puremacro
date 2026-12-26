> 🇬🇧 [English](../dsge_methods.md) · 🇪🇸 Español

# Resuelva un mismo modelo de Dynare con tres métodos

[Descargar el cuaderno](tutorials/dsge_methods.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

¿Cuánto debe ahorrar un hogar cuando la productividad es alta? Podemos comparar las respuestas de tres métodos numéricos con una política exacta. El mismo archivo de Dynare proporciona las ecuaciones, los parámetros y las varianzas de las innovaciones. Un breve archivo complementario de PureMacro indica qué observa el hogar, qué elige y en qué dominio se aproxima su política.

## 1. Conserve intacto el archivo de Dynare

Abra `tagged_growth.mod`, incluido en la biblioteca. El modelo tiene utilidad logarítmica, depreciación total y persistencia en el logaritmo de la productividad. La ecuación `[static]` determina el ahorro de largo plazo. Durante la transición, el hogar satisface la ecuación de Euler marcada con `[dynamic]`. Para ejecutar solo los comandos de Dynare use `pm.load(source).run()`. Para el ejercicio recursivo, asocie ese modelo con `projection_growth.pm`. Este es el contenido del archivo complementario.

```text
use "tagged_growth.mod";
recursive;
    observe k(-1), a;
    choose k;
    equation resources = 1;
    identities technology, resources;
    expect Euler;
    innovation productivity, gaussian(e);
    domain k(-1)=[.08,.35];
    domain a=[-.15,.15];
    feasible c>0, k>0;
    initial k=.16;
end;
solve(method=projection, orders=[8,4], seed=perturbation2, tol=1e-9, strict=true);
```

La primera ecuación dinámica lleva el nombre `goods market` en Dynare. La línea `equation resources = 1;` le asigna un nombre corto que solo se usa en el archivo complementario. Los índices empiezan en uno y siguen el orden de las ecuaciones dinámicas tras la expansión de macros, excluyendo las filas `[static]`. Una ecuación sin etiqueta ya tiene un nombre como `equation_1`. Revise los índices al cambiar el orden de las ecuaciones o las macros. La identidad `technology` proporciona el producto antes de que `resources` determine el consumo.

Ejecute los tres bloques de Python en orden. La aproximación de segundo orden proporciona la política inicial de ambos métodos globales. Cada uno utiliza 45 nodos de colocación y tres nodos de Gauss–Hermite.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import audit_policy, read_recursive_mod

references = files("puremacro.dsge").joinpath("_references")
source = references.joinpath("tagged_growth.mod")
companion = references.joinpath("projection_growth.pm")
model = pm.load(source, companion=companion)
projection = model.solve(method="declared")
local = model.solve(method="perturbation", order=2)
iteration = model.solve(method="time_iteration", orders=(8, 4),
                        seed="perturbation2", tol=1e-9, strict=True)
print(projection.summary())
print(iteration.summary())
print(projection.history)
```

- **Perturbación** aproxima la política alrededor del estado estacionario determinista. La regla local recibe como argumentos el capital heredado y la productividad que se observa hoy.
- **Iteración temporal** mantiene fija la política de mañana y actualiza la decisión de hoy en cada estado. Repite el cálculo hasta satisfacer los criterios de cambio en la política y de magnitud de los residuos.
- **Proyección** resuelve conjuntamente las decisiones de ahorro de todos los nodos. Cada paso de Newton incorpora el efecto de un cambio del ahorro sobre el capital de mañana y sobre la política de continuación interpolada. Una búsqueda lineal acorta el paso si es necesario. Al final se vuelven a revisar los residuos, la factibilidad y el dominio de integración.

En este ejemplo la proyección necesitó tres pasos de Newton y la iteración temporal diez actualizaciones. Los costos por paso difieren. Para elegir el método más rápido hay que medir los tiempos de ejecución.

## 2. Revise la precisión fuera de los nodos de ajuste

La ecuación de Euler y la restricción de recursos implican \(k_t=\alpha\beta\exp(a_t)k_{t-1}^{\alpha}\). Tome \(\alpha=0.33\) y \(\beta=0.95\) como en el archivo original. Evalúe las políticas en una malla independiente de 195 estados y eleve el orden de integración de tres a cinco.

```python
k, a = np.meshgrid(np.linspace(.083, .344, 15), np.linspace(-.127, .146, 13))
points = np.column_stack([k.ravel(), a.ravel()])
exact = .33 * .95 * np.exp(points[:, 1]) * points[:, 0]**.33
audit_problem = read_recursive_mod(companion, quadrature_order=5)
for label, rule in [("local", local), ("time_iteration", iteration), ("projection", projection)]:
    report = audit_policy(audit_problem, rule, points, tol=1e-4)
    error = np.max(abs(rule(points)[:, 0] - exact))
    print(label, error, report.summary())
    if label != "local":
        assert report.passed and error < 2e-6
```

| Política | Error máximo del ahorro | Residuo absoluto máximo de Euler |
| --- | ---: | ---: |
| Perturbación de segundo orden | 0.0074611 | 0.13455 |
| Iteración temporal | 0.00000114 | 0.0000259 |
| Proyección conjunta | 0.00000114 | 0.0000259 |

En los nodos de proyección el residuo fue menor que \(10^{-9}\). Entre nodos el residuo de Euler alcanza aproximadamente \(2.59\times10^{-5}\). Pruebe `model.solve(method="projection", orders=(5, 3))` y repita la evaluación. ¿Cuánto aumenta el error del ahorro? Una verificación en una malla no garantiza unicidad ni precisión en todo el dominio. Además, las innovaciones gaussianas tienen colas que se extienden más allá de cualquier rectángulo finito.

## 3. Identifique una restricción activa

El segundo modelo describe a una empresa que elige su capacidad. El archivo complementario `recursive_capacity.pm` declara `bounds k=[0,.3];` y `complementarity adjustment, k;`. PureMacro lo encuentra automáticamente junto al modelo del mismo nombre. Utilice interpolación lineal por tramos cerca del cambio de régimen.

```python
capacity = pm.load(references.joinpath("recursive_capacity.mod"))
bounded = capacity.solve(method="projection", basis="linear", orders=(8, 8),
                         seed="perturbation1", tol=1e-9, strict=True)
unconstrained = capacity.solve(method="perturbation", order=1)
state = [0., -.145]
print(unconstrained(state), bounded(state))
print(bounded.audit.max_residual, bounded.audit.max_kkt_residual)
assert unconstrained(state)[0] < 0
assert abs(bounded(state)[0]) < 1e-9
```

Sin capacidad heredada y con demanda baja, la regla local prescribe alrededor de −0.0328. La empresa sujeta a la restricción elige cero. En el límite inferior, un residuo esperado positivo de la ecuación de ajuste es compatible con la optimalidad. El residuo máximo sin transformar en la malla es 0.0944 y el residuo máximo escalado de complementariedad es inferior a \(10^{-9}\). En el límite superior se invierte el signo admisible. Dentro del intervalo la ecuación debe cumplirse con igualdad.

## Opciones y límites

- `model.solve()` conserva la solución local habitual de Dynare. Con un archivo complementario, `model.solve(method="declared")` y `solve_recursive_mod(companion)` utilizan el método allí declarado. Si se omite `solve(...)` se usa iteración temporal. Al cambiar de método se descartan los ajustes del método anterior. Los argumentos explícitos en Python sustituyen los declarados para el mismo método.
- El archivo complementario admite `method=perturbation` con `order=1` u `order=2`. Ambos métodos globales admiten `orders`, `basis` (`chebyshev`, `linear` o `smolyak`), `quadrature_order`, `tol`, `max_iter` y `seed`. Con Smolyak especifique un solo nivel. Al elegir `seed=perturbation1` o `seed=perturbation2` se proyectan **solo los valores iniciales** sobre el intervalo admisible de los controles. Un argumento explícito `initial_policy` en Python sustituye la regla de arranque declarada y los valores constantes.
- Use `strict=true` para lanzar una excepción si falla el método. En los resultados globales revise `converged` y `audit` cuando se omita esa opción. El método de proyección densa usa un límite predeterminado de 512 nodos y admite hasta 1,024 incógnitas escalares de política. Su jacobiano combina diferencias finitas de las ecuaciones con ponderaciones de interpolación.
- La [guía del archivo complementario](dsge_recursive_mod.md) detalla las ecuaciones estacionarias admitidas, la estructura de información y la secuencia temporal. El archivo complementario es una extensión de PureMacro. Consérvelo separado del archivo original de Dynare.

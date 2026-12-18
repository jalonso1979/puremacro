> 🇬🇧 [English](../dsge_adaptive.md) · 🇪🇸 Español

# 6. ¿Cuándo debe cerrar una empresa?

[Descargar el cuaderno](tutorials/dsge_adaptive.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una empresa paga por ajustar su capacidad. Una recesión puede hacer negativo el óptimo sin restricciones. Localizaremos la zona de cierre y mediremos con qué precisión la encuentran dos aproximaciones globales.

## Lea los dos archivos en conjunto

```python
from importlib.resources import files
import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm
from puremacro import dsge

source = files("puremacro.dsge").joinpath("_references/recursive_capacity.pm")
print(source.with_suffix(".mod").read_text())
print(source.read_text())
model = pm.load(source)
```

El archivo de Dynare define la demanda \(a_t=\rho a_{t-1}+e_t\) y el siguiente costo marginal de capacidad que toma en cuenta el ajuste de mañana.

\[
F_t=k_t-\bar k-a_t+\gamma(k_t-k_{t-1})
-\beta\gamma E_t(k_{t+1}-k_t).
\]

El archivo complementario asigna la ecuación `adjustment` al control \(0\le k_t\le0.3\). La empresa observa la capacidad heredada y la demanda actual. En el interior \(F_t=0\). Con capacidad nula, \(F_t\ge0\) es compatible con el óptimo porque aumentar la capacidad elevaría el costo. En la cota superior el signo se invierte. Son las condiciones de Karush–Kuhn–Tucker (KKT). En el cierre puede haber un residuo grande de la ecuación.

## Elija la prueba antes de resolver

Reserve 2,091 estados para la prueba final. Use tres nodos de cuadratura durante la solución y cinco para verificar la esperanza. Fije una tolerancia de 0.003 en las unidades de la prueba de optimalidad. Otra tolerancia rige la iteración en los nodos.

```python
k, a = np.meshgrid(np.linspace(.0001, .299, 41), np.linspace(-.149, .148, 51))
points = np.column_stack([k.ravel(), a.ravel()])

def fit(method, *, strategy="auto", tolerance=.003, q=3, check_q=5):
    return model.compare(
        points=points, adaptive=True, method=method, sparse_strategy=strategy,
        audit_tol=tolerance, quadrature_order=q, audit_quadrature_order=check_q,
        tol=1e-7, max_nodes=190, batch_size=10,
    )

mesh = fit("simplicial")
print(mesh.summary())
print(mesh.refinement.history.to_string(index=False))
mesh.refinement.plot()
plt.show()
```

En dos dimensiones el método simplicial forma triángulos, interpola linealmente y verifica los puntos medios de los lados y los centros. Imagine un triángulo que abarca empresas cerradas y empresas en operación. Un plano suaviza el quiebre de la política. Al añadir nodos en esa zona, los planos se encuentran más cerca de la frontera económica.

## Descubra una falla invisible para el algoritmo

Una malla dispersa combina funciones lineales por tramos a distintas resoluciones en cada eje. La estrategia original `frontier` sólo prueba puntos cuyos predecesores inmediatos ya están en la malla. Un cambio de capacidad puede aparecer sólo cuando varían a la vez la demanda y la capacidad heredada. Todos los puntos admisibles pueden parecer precisos mientras esta interacción pasa inadvertida.

```python
frontier = fit("sparse", strategy="frontier")
print(frontier.refinement.history.to_string(index=False))
print(frontier.refinement.probes.passed, frontier.refinement.audit.passed)
```

La regla de 22 nodos pasa las pruebas internas y falla en 149 estados reservados. El error KKT máximo llega a 0.0129. Para detectar interacciones, el método multidimensional predeterminado también comprueba puntos cuyos predecesores faltan. En dos y tres dimensiones explora un nivel adicional. Un residuo grande puede provocar la inserción de toda una cadena de predecesores. Cada inserción cuenta para el presupuesto.

## Interpole a través de la frontera de cierre

La política tiene un quiebre en cero. Con cotas fijas, el algoritmo disperso multidimensional usa una coordenada con signo \(z\). La proyección al intervalo define el control efectivo en cada fecha, incluidas las fechas futuras dentro de la esperanza. Resuelva el sistema con \(m>0\).

\[
k_t=\min(0.3,\max(0,z_t)),\qquad F_t + m(z_t-k_t)=0.
\]

Si \(z_t<0\), la empresa cierra y \(F_t=-m z_t>0\). En el interior \(k_t=z_t\), por lo que \(F_t=0\). Repita el argumento para la cota superior. Toda escala positiva da las mismas condiciones económicas, aunque el error de interpolación puede cambiar. La primera solución usa la escala declarada de la ecuación. Para refinar, PureMacro estima la mediana de las pendientes positivas del costo marginal esperado respecto al control en nodos interiores. Conserva la escala original si no encuentra una pendiente válida.

```python
sparse = fit("sparse")
print(sparse.refinement.history.to_string(index=False))
rules = [("frontier", frontier), ("sparse", sparse), ("simplicial", mesh)]
for label, result in rules:
    r = result.refinement
    print(label, r.summary())
    print((~r.audit.diagnostics.passed).sum(), "/", len(points))
```

Las tres corridas parten de 17 nodos. La regla dispersa mejorada llega a 27 nodos y una violación KKT máxima de 0.00133. La triangulación termina en 38 nodos y alrededor de 0.00290. Ambas pasan todos los estados reservados al verificar la ecuación original y las condiciones de factibilidad. La cantidad de nodos por sí sola no mide el tiempo de cómputo.

## Ejercicio — prediga la fecha de reapertura

La demanda cae 0.14 desde el estado estacionario. ¿Qué aproximaciones coinciden en la decisión de operar? ¿Cuánto difieren sus cantidades al reabrir?

```python
demand = np.linspace(-.15, -.08, 301)
states = np.column_stack([np.full_like(demand, .05), demand])
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for label, solution in rules:
    paths = dsge.simulate_local_global(solution, [-.14, 0, 0])
    print(label, solution.refinement.accepted, paths.levels.round(6))
    ax.plot(demand, solution.global_solution(states)[:, 0], label=label)
ax.axvline(-.14, color="black", ls="--", lw=1)
ax.set(xlabel="Demanda al impacto", ylabel="Capacidad elegida")
ax.legend()
plt.show()
```

La regla lineal propone −0.00967 unidades al impacto. La regla dispersa original mantiene la empresa abierta con unas 0.00253 unidades. Ambas reglas aceptadas cierran en la fecha 0. En la fecha 1 la regla dispersa mejorada reabre con 0.00214 y la simplicial con 0.00320. Coinciden en la fecha pero difieren en unas 0.00106 unidades. Una tolerancia en costos marginales no acota directamente esta diferencia de cantidades.

## Ejercicio — exija más precisión

Fije una tolerancia más exigente de 0.0005. Cambie también la regla de cuadratura. ¿Cómo interactúan la cantidad de nodos de la política y la cantidad de nodos de integración?

```python
for q, check_q in [(3, 5), (5, 7)]:
    refined = fit("sparse", tolerance=.0005, q=q, check_q=check_q)
    report = refined.refinement
    print(q, check_q, report.summary(), (~report.audit.diagnostics.passed).sum())
```

La solución con tres puntos usa 47 nodos de política y falla en cuatro pruebas. Con cinco puntos de integración la política usa 38 nodos y pasa la auditoría de siete puntos en esta muestra. Cambiaron tanto la integración como la interpolación. Para una investigación use estados nuevos después del ajuste, aumente más el orden y siga las cantidades de interés. El [capítulo 12](dsge_paths.md) estudia una secuencia de choques.

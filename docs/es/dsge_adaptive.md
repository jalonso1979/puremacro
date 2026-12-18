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

def fit(method):
    return model.compare(
        points=points, adaptive=True, method=method, audit_tol=.003,
        audit_quadrature_order=5, tol=1e-7, max_nodes=190, batch_size=10,
    )

mesh = fit("simplicial")
print(mesh.summary())
print(mesh.refinement.history.to_string(index=False))
mesh.refinement.plot()
plt.show()
```

En dos dimensiones el método simplicial forma triángulos, interpola linealmente y verifica los puntos medios de los lados y los centros. Añade nodos donde fallan esas pruebas. Imagine un triángulo que abarca empresas cerradas y empresas en operación. Un plano suaviza el quiebre de la política. Al añadir nodos en esa zona, los planos se encuentran más cerca de la frontera económica.

## ¿Basta una malla aún más pequeña?

```python
sparse = fit("sparse")
for result in [mesh, sparse]:
    r = result.refinement
    print(r.summary())
    print(r.history.iloc[-1][["nodes", "failed_probes"]])
    print((~r.audit.diagnostics.passed).sum(), "/", len(points))
```

La alternativa dispersa combina funciones base lineales por tramos y jerárquicas. Prueba los niveles siguientes. Con esta calibración ambas corridas parten de 17 nodos. La triangulación termina en 38 y pasa las 2,091 pruebas. La malla dispersa se detiene en 22 sin fallas internas, pero falla en 149 estados reservados. Su error KKT máximo ronda 0.0129. El número de nodos por sí solo no mide el tiempo ni la fiabilidad.

## Ejercicio — prediga la fecha de reapertura

La demanda cae 0.14 al partir del estado estacionario determinista. Compare las primeras tres fechas y explique qué problema habría al reportar la solución dispersa.

```python
for solution in [mesh, sparse]:
    paths = dsge.simulate_local_global(solution, [-.14, 0, 0])
    print(solution.refinement.accepted, paths.levels.round(6))
```

La regla lineal propone −0.00967 unidades al impacto. La regla global aceptada cierra en la fecha 0 y reabre en la fecha 1 con 0.00320 unidades. La aproximación dispersa mantiene la empresa abierta con unas 0.00253 unidades al impacto. Aquí la falla importa para el margen extensivo. En una investigación varíe el dominio y la cuadratura, use otra muestra de prueba tras ajustar el método y vuelva a comparar las fechas. El [capítulo 12](dsge_paths.md) estudia una secuencia de choques.

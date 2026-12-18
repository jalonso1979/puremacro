> 🇬🇧 [English](../dsge_local_global.md) · 🇪🇸 Español

# A. ¿Cuándo conviene pasar de una política local a una solución global?

[Descargar el cuaderno](tutorials/dsge_local_global.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una aproximación local puede funcionar cerca del estado estacionario. Lejos de
él, puede perder curvatura o recomendar una decisión inviable. Aquí usamos la
regla local para iniciar la iteración temporal y evaluamos ambas políticas en
estados elegidos independientemente de la malla. Primero estudiamos el ahorro
en un modelo con solución exacta. Después identificamos cuándo una empresa
reduce a cero su capacidad productiva.

Ejecute los bloques de Python en orden. Los dos ejemplos instalados combinan
un `.mod` de Dynare con un [archivo complementario recursivo](dsge_recursive_mod.md).
Este identifica los acervos heredados, las observaciones actuales, las
decisiones y las condiciones de equilibrio. Las soluciones local y global
usan las mismas ecuaciones calibradas.

## 1. Medir los errores de ahorro lejos del estado estacionario

El hogar tiene utilidad logarítmica y el capital se deprecia por completo.
La producción es \(y_t=\exp(a_t)k_{t-1}^{\alpha}\), con \(\alpha=0.33\) y
factor de descuento \(\beta=0.95\). El logaritmo de la productividad sigue un
AR(1) con persistencia 0.5 y desviación estándar de la innovación de 0.02.
El hogar observa la productividad actual antes de ahorrar. La política
exacta es \(k_t=\alpha\beta y_t\).

Use grados de Chebyshev 8 y 4 para obtener una malla de 9 por 5 nodos.
Compruebe la solución en otros 195 estados. El cálculo emplea tres nodos de
Gauss–Hermite. La auditoría emplea cinco nodos para las tres políticas.
`local_order=2` inicia la iteración con la política cuadrática y conserva
la comparación de primer orden.

```python
from importlib.resources import files
import numpy as np
from puremacro.dsge import solve_local_global, solve_recursive_mod

examples = files("puremacro.dsge").joinpath("_references")
source = examples.joinpath("recursive_growth.pm")
k, a = np.meshgrid(np.linspace(.083, .344, 15), np.linspace(-.127, .146, 13))
points = np.column_stack((k.ravel(), a.ravel()))
result = solve_local_global(
    source, points=points, local_order=2, orders=(8, 4), tol=1e-8,
    quadrature_order=3, audit_quadrature_order=5, audit_tol=1e-4, strict=True,
)
print(result.summary())
print(result.local_policy.to_frame())
```

**Verifique las fechas.** La pendiente del ahorro respecto a la productividad
actual es aproximadamente 0.177058. El coeficiente de la productividad
rezagada en Dynare es aproximadamente 0.088529. Usarlo directamente con
la observación actual reduciría la respuesta a la mitad.
`local_policy.to_frame()` muestra las pendientes en el orden de `observe`.
`local_solution.decision_rules()` conserva la representación en estados
rezagados e innovaciones.

Compare el ahorro en niveles con la solución exacta. Repita la iteración
temporal desde el valor inicial constante de 0.16 del archivo complementario.

```python
exact = .33 * .95 * np.exp(points[:, 1]) * points[:, 0]**.33
for name, policy in [
    ("linear", result.first_order_policy),
    ("quadratic", result.local_policy),
    ("global", result.global_solution),
]:
    print(name, np.max(np.abs(policy(points)[:, 0] - exact)))
assert result.passed
assert result.global_audit.max_kkt_residual < 1e-4

cold = solve_recursive_mod(source, orders=(8, 4), tol=1e-8, strict=True)
print(cold.iterations, result.global_solution.iterations)
np.testing.assert_allclose(cold(points), result.global_solution(points), atol=1e-7, rtol=0)
```

| Política | Error absoluto máximo del ahorro | Residuo absoluto máximo de Euler |
|---|---:|---:|
| Primer orden | 0.0155085 | 0.313163 |
| Segundo orden | 0.0074611 | 0.134549 |
| Global | 0.00000114 | 0.0000259 |

En esta calibración, el inicio de segundo orden requirió **7 iteraciones
temporales** y el inicio constante requirió 15. Calcular la perturbación
también lleva tiempo. Las cifras cuentan únicamente las iteraciones
temporales. Las dos políticas globales coincidieron con un margen de
\(10^{-7}\) en los estados de prueba.

**Cambie la persistencia.** Use `params={"rho": .3}` en ambas llamadas.
La fracción exacta de ahorro sigue siendo \(\alpha\beta\) porque la
producción futura se cancela en la ecuación de Euler. Cambia el coeficiente
rezagado y se mantiene fija la pendiente respecto a la productividad
observada. Si aumenta la persistencia, algunos estados futuros pueden salir
del dominio declarado.

## 2. Identificar cuándo se activa la restricción de capacidad

Una empresa comienza con \(k_{t-1}\), observa una desviación de la demanda
\(a_t\) y elige capacidad \(0\le k_t\le 0.3\). Minimiza la suma esperada y
descontada de los costos de desviarse de la demanda y ajustar la capacidad,

\[
\frac{1}{2}(k_t-\bar k-a_t)^2+
\frac{\gamma}{2}(k_t-k_{t-1})^2 .
\]

Los costos de ajuste hacen que la elección óptima de mañana influya en la
decisión de hoy. Con \(\bar k=0.05\), \(\gamma=1.2\) y \(\beta=0.94\), la
ecuación interior es

\[
F_t=k_t-\bar k-a_t+\gamma(k_t-k_{t-1})
-\beta\gamma E_t[k_{t+1}-k_t]=0.
\]

La fuente de Dynare contiene la igualdad. El archivo complementario la
asocia con las cotas de capacidad. En la cota inferior \(F_t\geq 0\) y en
la superior \(F_t\leq 0\). Un residuo positivo con capacidad nula puede
ser óptimo.

```text
observe k(-1), a;
choose k;
expect adjustment;
innovation demand, gaussian(e);
bounds k=[0,.3];
complementarity adjustment, k;
```

En una caída de la demanda la solución sin restricciones recomienda
capacidad negativa. `project_bounds=True` proyecta **solo los valores
iniciales** al intervalo factible. La iteración temporal resuelve el
problema con restricciones. La comparación local conserva las decisiones
negativas originales. La interpolación lineal por tramos ayuda a representar
el cambio de pendiente cerca de la cota inferior.

Cada eje tiene un nodo más que el orden especificado. Compare 180 y 2,244
nodos usando los mismos 2,091 estados de prueba en ambas mallas. Fije
`audit_tol=.003`, el uno por ciento de la amplitud del intervalo de
capacidad, para este ejercicio. La tolerancia se aplica al residuo de
complementariedad. No establece una cota directa del error de la política.

```python
capacity = examples.joinpath("recursive_capacity.pm")
k, a = np.meshgrid(np.linspace(.0001, .299, 41), np.linspace(-.149, .148, 51))
check = np.column_stack((k.ravel(), a.ravel()))

def capacity_solve(orders):
    return solve_local_global(
        capacity, points=check, orders=orders, basis="linear",
        project_bounds=True, quadrature_order=3, audit_quadrature_order=5,
        tol=1e-7, audit_tol=.003,
    )

coarse = capacity_solve((9, 17))
fine = capacity_solve((33, 65))
for run in [coarse, fine]:
    print(run.summary())
    diag = run.global_audit.diagnostics
    worst = diag.max_kkt_residual.idxmax()
    print(run.global_audit.points.loc[worst].to_dict(), diag.max_kkt_residual[worst])

assert coarse.global_solution.converged and not coarse.passed
assert fine.passed
print(fine.local_policy([0., -.15]), fine.global_solution([0., -.15]))
```

| Nodos de capacidad × demanda | Convergencia en nodos | Máximo residuo de complementariedad | Estados que fallan |
|---|---|---:|---:|
| 10 × 18 | Sí | 0.006228 | 23 |
| 34 × 66 | Sí | 0.001849 | 0 |

Ambas mallas convergen. Solo la fina cumple el criterio de prueba. Con
capacidad heredada nula y \(a_t=-0.15\), la regla local da −0.03496 y la
solución con restricciones elige cero. El máximo residuo absoluto de la
ecuación en la malla fina es aproximadamente 0.095. El residuo de
complementariedad mide la condición de optimalidad que corresponde en
la cota inferior.

![Políticas de capacidad local y global con una ampliación del umbral de cierre](../assets/local_global_capacity_es.svg)

*Sin capacidad heredada, una caída suficientemente fuerte de la demanda
hace que la empresa cierre. La malla gruesa suaviza la transición cerca
de la cota inferior. El panel derecho amplía las mismas políticas en torno
al umbral.*

Repita la comparación con otra capacidad heredada al sustituir
`np.zeros_like(demand)` por `np.full_like(demand, .04)`.

```python
import matplotlib.pyplot as plt

demand = np.linspace(-.15, .035, 251)
states = np.column_stack((np.zeros_like(demand), demand))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
for ax in axes:
    ax.axhline(0, color="#8b939a", linewidth=1)
    for policy, label, color, style in [
        (fine.local_policy, "Local", "#953e54", "--"),
        (coarse.global_solution, "Global 10 × 18", "#b57317", "-."),
        (fine.global_solution, "Global 34 × 66", "#006c79", "-"),
    ]:
        ax.plot(demand, policy(states)[:, 0], style, color=color, label=label, linewidth=2)
    ax.set_xlabel("Choque de demanda")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
axes[0].set_ylabel("Capacidad elegida")
axes[0].set_title("Capacidad heredada nula", loc="left")
axes[0].set_xticks([-.15, -.11, -.07, -.03, .01])
axes[0].legend(frameon=False, fontsize=9)
axes[1].set_title("Cerca del umbral de cierre", loc="left")
axes[1].set(xlim=(-.081, -.063), ylim=(-.00065, .002))
axes[1].set_xticks([-.08, -.076, -.072, -.068, -.064])
plt.show()
```

## 3. Aplicar el procedimiento a otro modelo

- Respete las restricciones del [archivo complementario recursivo](dsge_recursive_mod.md).
  Incluya un `steady_state_model` verificado o un valor inicial mediante
  `initval`, una variable endógena rezagada y una solución local determinada.
  Los comandos de la fuente como `stoch_simul` quedan sin ejecutar. `params`
  sigue la convención de `read_mod`.
- Introduzca cada estado de prueba en una fila de una matriz numérica, en el
  orden de `observe`. Un DataFrame requiere las mismas columnas en el mismo
  orden. Incluya puntos entre nodos, extremos del dominio, choques adversos y
  estados cercanos a posibles cambios de régimen.
- Revise `global_solution.history` y `global_solution.audit` para comprobar
  la convergencia en nodos. `global_audit.diagnostics` contiene las pruebas
  por estado, incluidas la factibilidad y la probabilidad futura de salir del
  dominio. Cualquier salida hace fallar la prueba. La auditoría extrapola
  para el diagnóstico y conserva la opción de extrapolación de la política
  devuelta. La cuadratura gaussiana finita comprueba solo los nodos elegidos.
  Amplíe los dominios y varíe la cuadratura por separado.
- `result.passed` exige convergencia global, permanencia en el dominio en
  los nodos y una auditoría global independiente satisfactoria. Con
  `strict=True`, el incumplimiento genera una excepción. Los errores de la
  política local permanecen visibles. Por defecto, un inicio local inviable
  genera una excepción. La proyección no corrige un consumo negativo.
- Para usar la línea de comandos, guarde los estados en `points.csv` con
  encabezados `k(-1),a` para el ejemplo de crecimiento. Desde la raíz del
  repositorio ejecute

```bash
puremacro-dynare local-global puremacro/dsge/_references/recursive_growth.pm --points points.csv --orders 8,4 --order 2 --audit-quadrature 5 --format json
```

### Cómo cambia PureMacro las coordenadas

Sea \(v\) el vector de desviaciones de los estados rezagados e innovaciones
actuales de la regla local. Si \(S\) transforma estas entradas en estados
observados a primer orden y \(C\) las transforma en decisiones, la nueva
pendiente \(A\) debe satisfacer \(AS=C\). PureMacro comprueba que \(S\)
tenga rango fila completo y que la respuesta reconstruida coincida.
A segundo orden resta la curvatura ya incorporada en las observaciones
antes de transformar la matriz hessiana de la decisión. También conserva la
corrección aditiva por riesgo en `local_policy.risk_adjustment`. Revise
`local_policy.observation_condition` si las variables tienen escalas muy
distintas.

La comparación local evalúa polinomios de Taylor en niveles dados. No
simula trayectorias con poda. Admite los órdenes uno y dos. Una transformación
singular o inconsistente genera una excepción. Una auditoría satisfactoria
cubre los estados y la cuadratura indicados. No demuestra unicidad ni
precisión en todo el espacio de estados.

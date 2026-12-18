> 🇬🇧 [English](../dsge_paths.md) · 🇪🇸 Español

# 12. ¿Cuándo cambia una decisión ante un choque?

[Descargar el cuaderno](tutorials/dsge_paths.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una empresa recibe dos malas noticias seguidas. ¿Reduce su capacidad,
suspende la producción o sigue operando a la espera de una recuperación?
La respuesta depende de la capacidad heredada tras el primer choque. Vamos
a seguir sus decisiones con las mismas innovaciones en cada simulación y
a medir cuándo falla una aproximación local.

Ejecute los bloques de Python en orden. Primero verificaremos las fechas
en un modelo de crecimiento con solución exacta. Luego estudiaremos a la
empresa durante la recesión. Ambos ejemplos se distribuyen con PureMacro.
Como preparación, consulte la guía de [políticas locales y globales](dsge_local_global.md).

## 1. Someter cada política a las mismas noticias

En el modelo de crecimiento, el logaritmo de la productividad sigue
\(a_t=0.5a_{t-1}+e_t\). El hogar observa \(a_t\) y el capital heredado
\(k_{t-1}\) antes de elegir \(k_t\). La desviación estándar de la innovación
es 0.02. La primera sorpresa llega en la fila cero. Resolvemos una vez y
aplicamos la política a varias secuencias de noticias.

```python
from importlib.resources import files
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from puremacro.dsge import solve_local_global, simulate_local_global

sources = files("puremacro.dsge").joinpath("_references")
capital, productivity = np.meshgrid(np.linspace(.083, .344, 15),
                                    np.linspace(-.127, .146, 13))
growth = solve_local_global(
    sources.joinpath("recursive_growth.pm"),
    points=np.column_stack((capital.ravel(), productivity.ravel())),
    local_order=2, orders=(8, 4), tol=1e-8, audit_quadrature_order=5, strict=True,
)
shock = np.r_[.02, np.zeros(11)]
paths = simulate_local_global(growth, shock, strict=True)
print(paths.initial_lags)
print(paths.linear_irf.head(3))
print(paths.accuracy_report()[["passed", "failed_dates", "max_kkt_residual"]])
```

Una **respuesta** es la diferencia entre el nivel con los choques indicados
y el nivel de referencia para la misma política. Por omisión, la trayectoria
de referencia utiliza innovaciones nulas. Las políticas parten de los mismos
niveles heredados. Después, cada política acumula los efectos de sus propias
decisiones. En una economía no lineal la trayectoria de referencia puede
variar incluso con innovaciones nulas.

Elija la medida que corresponda a su pregunta.

| Resultado | Cálculo |
|---|---|
| `paths.levels.loc["global"]` | Política global con las identidades no lineales originales |
| `paths.baseline.loc["local_2"]` | Regla cuadrática de decisión en el escenario de referencia, con las mismas identidades |
| `paths.responses.loc["local_1"]` | Diferencia de escenarios con la regla lineal de decisión y la contabilidad no lineal |
| `paths.linear_irf` | Perturbación de primer orden de todas las variables, para comparar con Dynare |
| `paths.pruned_irf` | Perturbación de segundo orden con poda de todas las variables, disponible con `local_order=2` |

En la primera fila de `linear_irf` el producto aumenta 0.011296, el consumo
0.007754, el ahorro 0.003541 y el logaritmo de la productividad 0.020000,
aproximadamente. La prueba de regresión coteja las cuatro series en doce
fechas con una ejecución de Dynare 7.2 del mismo archivo y una tolerancia
absoluta de \(10^{-10}\). La identidad no lineal de producción implica un
aumento del producto de \(\bar y[\exp(0.02)-1]\), algo mayor que
\(\bar y\,0.02\) en la respuesta lineal. Las columnas responden a preguntas
económicas distintas.

La poda lleva por separado los componentes de primer y segundo orden. Solo
los de primer orden entran en los términos cuadráticos del período siguiente.
En `local_2` la regla cuadrática se evalúa directamente en el estado alcanzado
tras cada decisión. Las trayectorias pueden divergir con el tiempo.

## 2. Verificar la contabilidad y la regla de ahorro

Con utilidad logarítmica y depreciación completa, la solución exacta es
\(k_t=0.33\times0.95\,y_t\). Calcule la trayectoria de referencia usando
su propio capital heredado cada período. Si sustituyera este capital por el
de la política global, ocultaría parte del error acumulado.

```python
k_prev, a_prev = paths.initial_lags[["k", "a"]]
exact = []
for e in shock:
    a_prev = .5*a_prev + e
    k_prev = .33*.95*np.exp(a_prev)*k_prev**.33
    exact.append(k_prev)

for method in ("local_1", "local_2", "global"):
    frame = paths.levels.loc[method]
    np.testing.assert_allclose(frame.c + frame.k, frame.y, atol=1e-12, rtol=0)
    print(method, np.max(np.abs(frame.k - exact)))
np.testing.assert_allclose(paths.levels.loc["global"].k, exact, atol=1e-5, rtol=0)
fig = paths.plot_irfs(["y", "c", "k"])
fig.axes[-1].set_xlabel("Fecha")
handles, _ = fig.axes[0].get_legend_handles_labels()
fig.axes[0].legend(handles, ["Primer orden", "Segundo orden", "Global"], ncol=3,
                   loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
plt.show()
```

Las tres políticas satisfacen la restricción de recursos porque el archivo
complementario reconstruye el consumo a partir del ahorro. Esto aporta poca
información sobre la optimalidad. En cada estado visitado, la evaluación
integra la ecuación de Euler con cinco nodos de cuadratura. La innovación que
se observará mañana no interviene en esta esperanza. El máximo residuo
absoluto de Euler es aproximadamente \(4.21\times10^{-4}\) con la regla
lineal, \(5.84\times10^{-7}\) con la cuadrática y \(1.51\times10^{-5}\) con
la solución global. Cerca del estado estacionario la aproximación cuadrática
es especialmente precisa. Compare con [una muestra más amplia de estados](dsge_local_global.md)
antes de elegir el método.

## 3. Analizar un cierre temporal

La empresa procura ajustar su capacidad a la demanda y paga un costo de
ajuste. El archivo complementario impone \(0\leq k_t\leq 0.3\). Partimos
de \(k_{-1}=0.05\) y \(a_{-1}=0\). Una prueba de tensión extrema introduce
las innovaciones −0.15 y −0.04, seguidas de ceros. La demanda obedece a
\(a_t=0.45a_{t-1}+e_t\), por lo que la segunda desviación es −0.1075. La
primera innovación equivale a 7.5 desviaciones estándar. Medimos las
consecuencias de esa caída sin estimar su probabilidad.

```python
firm = solve_local_global(
    sources.joinpath("recursive_capacity.pm"),
    points=[[0., -.15], [.06, -.12], [.05, 0.]],
    adaptive=True, max_nodes=120, tol=1e-7, project_bounds=True,
    audit_tol=.003, audit_quadrature_order=5, strict=True,
)
demand = pd.DataFrame({"e": [-.15, -.04] + [0.]*6})
slump = simulate_local_global(firm, demand, strict=True)
print(slump.levels.k.unstack("method").round(6))
print(slump.binding_dates)
print(slump.accuracy_report().loc["shock"].T)
print(slump.residuals.loc["shock"].loc["global"].head(3))
print(slump.kkt_residuals.loc["shock"].loc["global"].head(3))
assert slump.binding_dates.index.get_level_values("date").tolist() == [0, 1]
fig = slump.plot_constraints("k", figsize=(8, 3.7))
ax = fig.axes[0]
ax.set(xlabel="Fecha", ylabel="Capacidad elegida")
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ["Primer orden", "Global", "En la cota", "Inviable"], ncol=4,
          loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
plt.show()
```

![Capacidad por fecha, con dos decisiones en la cota global y tres decisiones locales negativas](../assets/dsge_paths_es.svg)

*La solución global suspende la producción durante dos fechas y vuelve
a operar en la fecha 2 con capacidad cercana a 0.00836. La regla lineal
recomienda −0.01394 al inicio y tarda un período más en volver a una
capacidad positiva.*

`project_bounds=True` corrige únicamente el punto de partida del algoritmo.
Las decisiones locales negativas siguen visibles. En la fecha 1 la regla
local hereda capital negativo, fuera del dominio declarado. La fecha de la
primera infracción y la de la primera salida del dominio pueden diferir.

En una cota inferior el residuo esperado de ajuste debe ser no negativo. Un
residuo positivo durante el cierre es compatible con un residuo nulo de
Karush–Kuhn–Tucker (KKT). `binding_tol` mide la cercanía a una cota. El
programa verifica la factibilidad de las decisiones por separado con un
margen numérico de \(10^{-10}\). Elevar `audit_tol` no vuelve factible una
decisión negativa.

## 4. Ejercicios resueltos

**¿Cuánto cuesta la segunda sorpresa?** Introduzca la primera sorpresa en
ambos escenarios. Compare el efecto adicional sobre la reapertura. Antes
de la segunda sorpresa la respuesta debe ser nula.

```python
one_hit = demand.copy()
one_hit.loc[1, "e"] = 0.
extra = simulate_local_global(firm, demand, baseline=one_hit)
print(extra.responses.loc["global", "k"].head(4))
print(extra.accuracy_report()[["passed", "max_kkt_residual"]])
assert abs(extra.responses.loc[("global", 0), "k"]) < 1e-12
assert extra.responses.loc[("global", 2), "k"] < 0.
```

Las dos economías llegan a la fecha 1 con capacidad nula. La segunda
sorpresa reduce la capacidad en la fecha 2 en unas 0.0085 unidades.
Cerca del umbral, pequeños errores de interpolación pueden cambiar la
primera fecha de reapertura. Repita el cálculo con una tolerancia menor y
más nodos antes de interpretar decisiones positivas muy pequeñas.

**¿Qué ocurre fuera del dominio declarado?** Fije el capital heredado en
0.20 y la productividad heredada en 0.01. Introduzca una sorpresa en el
segundo período del modelo de crecimiento. Localice la primera fecha fallida.

```python
stress = simulate_local_global(
    growth, [.01, .18, 0.], initial_lags={"k": .20, "a": .01},
)
print(stress.states.loc["shock"].loc["global"])
print(stress.diagnostics.loc["shock"].loc["global"][["state_inside", "failure"]])
assert not stress.passed
assert stress.levels.loc["global"].iloc[1:].isna().all().all()
```

En la fecha 1 la productividad alcanza 0.1875 y supera el límite de 0.15.
La simulación global registra ese estado, interrumpe esa trayectoria y
deja en blanco las decisiones no disponibles. La referencia se conserva.
Una regla local puede continuar fuera del dominio si sus ecuaciones siguen
definidas, y esas fechas fallan la verificación de dominio. Ampliar el
dominio requiere resolver de nuevo y evaluar la nueva aproximación.

## Cómo interpretar su propio experimento

- Entregue una matriz en el orden de `varexo` del archivo original. Cada
  fila avanza un período. Las columnas de un DataFrame deben identificar
  los choques y las fechas deben ser únicas, crecientes y coincidir en los
  dos escenarios. Use las innovaciones realizadas en unidades del modelo.
  No se aplica otra transformación de covarianza o escala.
- `initial_lags` usa nombres de variables rezagadas como `"k"` y valores
  en niveles. Las entradas omitidas toman el estado estacionario determinista.
  `states` respeta el orden de `observe`. El primer capital reportado es el
  elegido en la fecha cero. Rigen las restricciones de los [archivos
  recursivos](dsge_recursive_mod.md). Las respuestas están condicionadas a las
  secuencias suministradas, sin promediar sobre posibles historias futuras.
- `accuracy_report()` devuelve una tabla independiente por escenario y método.
  `first_exit` se refiere a un estado visitado. `max_exit_mass` se refiere
  a los nodos de cuadratura condicional. Una masa positiva fuera del dominio
  invalida esa prueba. Una regla finita no cubre todo el soporte gaussiano.
- `passed` exige que la solución original esté aprobada y que ambas
  trayectorias globales superen las pruebas. `strict=True` lanza una excepción
  en caso contrario. Los fallos locales se conservan para comparar. Las
  referencias lineal y con poda no imponen restricciones. Ninguna trayectoria
  garantiza la precisión en todos los estados.

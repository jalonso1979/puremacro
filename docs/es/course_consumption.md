> 🇬🇧 [English](../course_consumption.md) · 🇪🇸 Español

# 3. Consumo y ahorro con riesgo de ingresos

[Descargar el cuaderno](tutorials/course_consumption.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Dos hogares empiezan el periodo sin riqueza. Uno recibe ingresos bajos y gasta todo lo que gana. El otro recibe ingresos altos y ahorra casi un tercio. ¿Por qué son óptimas ambas decisiones?

En este capítulo resolverá un mismo problema mediante el método de la malla endógena (EGM) y la iteración de la función de valor (VFI). Comprobará la optimalidad en el límite de crédito y aislará el efecto del riesgo sobre el ahorro. Ejecute las celdas en orden.

## 3.1. Leer el presupuesto del hogar

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/household.mod").read_text()
print(source)
beta, gamma, r, w = .96, 2., .02, 1.
params = dict(beta=beta, gamma=gamma, r=r, w=w)
egm = dp.solve_mod(source, params=params)
a, z = egm.grids["a"], egm.grids["z"]
print("Ingresos laborales", np.round(w*np.exp(z), 3))
print("Probabilidades de transición desde el estado más bajo", egm.P[0].round(4))
```

El hogar observa sus activos \(a\) y el logaritmo de su eficiencia \(z\). El ingreso laboral es \(w e^z\). La cadena de Rouwenhorst aproxima un AR(1) con persistencia de 0.9 y una desviación estándar de las innovaciones de 0.15. `P[i, j]` indica la probabilidad del estado `j` mañana dado el estado `i` hoy.

Con precios fijos, un activo libre de riesgo y sin posibilidad de endeudarse, el problema es

\[
V(a,z)=\max_{a'\ge0,\ c>0}
 \left\{u(c)+\beta\sum_jP_{zj} V(a',z_j)\right\},
\qquad c=(1+r)a+w e^z-a'.
\]

Aquí \(u(c)=(c^{1-\gamma}-1)/(1-\gamma)\), de modo que \(u(c)=1-1/c\) para esta calibración. Los ingresos del periodo siguiente todavía son inciertos cuando el hogar decide cuánto ahorrar. La condición \(\beta(1+r)=0.9792<1\) incentiva el consumo presente. La posibilidad de varios periodos consecutivos con ingresos bajos incentiva la acumulación de reservas.

## 3.2. Localizar el límite de crédito en la regla de ahorro

```python
c, ap = egm.policy("c"), egm.policy("a(+1)")
mu = egm.distribution
assert c.shape == ap.shape == mu.shape == (120, 5)
np.testing.assert_allclose(c + ap, (1+r)*a[:, None] + w*np.exp(z), atol=1e-12, rtol=0)
assert np.all(c > 0) and ap.min() >= 0 and ap.max() < a[-1]
print("Sin riqueza inicial, las columnas indican ingresos, consumo y activos futuros")
print(np.column_stack((w*np.exp(z), c[0], ap[0])).round(5))
binding = ap <= 1e-10
print(f"Proporción que elige activos nulos {mu[binding].sum():.2%}")
```

Con riqueza inicial nula y el ingreso más bajo, el hogar recibe 0.50246 y lo gasta todo. Con el ingreso más alto recibe 1.99022 y ahorra aproximadamente 0.61038. La proporción de hogares restringidos es **12.05%**. Se calcula con la masa estacionaria de los hogares que **eligen** activos nulos para mañana. Ponderar por igual todos los puntos de la malla daría otra estadística.

En un óptimo interior, sacrificar hoy una unidad de consumo produce en esperanza la misma utilidad marginal descontada mañana. Definimos la brecha relativa

\[
g=1-\beta(1+r)c^\gamma
\sum_j P_{zj}\,c(a',z_j)^{-\gamma}.
\]

Para \(a'>0\) buscamos \(g=0\). Cuando \(a'=0\) se requiere \(g\ge0\). Una brecha positiva en ese punto indica que el hogar se beneficiaría de poder endeudarse. Exigir igualdad en todos los estados clasificaría erróneamente una solución de esquina válida.

```python
expected = np.zeros_like(c)
for j in range(len(z)):
    tomorrow = np.interp(ap, a, c[:, j])
    expected += egm.P[:, j]*tomorrow**(-gamma)
gap = 1 - beta*(1+r)*c**gamma*expected
violation = np.where(binding, np.maximum(-gap, 0.), np.abs(gap))
print("Brecha con activos nulos", gap[0].round(5))
print("Error máximo y media poblacional", violation.max(), np.sum(mu*violation))
assert violation.max() < 3e-5
np.testing.assert_allclose(mu.sum(), 1., atol=1e-12, rtol=0)
np.testing.assert_allclose(egm.mean("c"), r*egm.mean("a") + egm.mean("w*exp(z)"), atol=1e-8, rtol=0)
```

Con el menor ingreso y sin riqueza la brecha ronda 0.114. La **violación** máxima de las condiciones de optimalidad apenas alcanza \(1.91\times10^{-5}\). La última comprobación utiliza la estacionariedad. Los activos medios de mañana coinciden con los de hoy, de modo que los intereses y los ingresos laborales financian el consumo medio.

## 3.3. Comparar el ahorro continuo y el discreto

EGM parte de posibles niveles de activos **del siguiente periodo** e invierte la utilidad marginal para recuperar el consumo actual. El presupuesto da el activo actual asociado a cada candidato. La interpolación de la regla sobre la malla original permite elegir un ahorro entre nodos. Para propagar la distribución, PureMacro reparte cada elección situada entre dos nodos en proporciones que preservan su media.

VFI evalúa cada nivel de activos futuros en la malla finita y elige el que proporciona mayor valor. Compare las reglas en un estado y compruebe por separado sus 120 alternativas.

```python
vfi = dp.solve_mod(source, params=params, method="vfi")
discrete = vfi.policy("a(+1)")
i, j = 10, 2
resources = (1+r)*a[i] + w*np.exp(z[j])
candidate_c = resources - a
feasible = candidate_c > 0
score = np.full(len(a), -np.inf)
score[feasible] = 1 - 1/candidate_c[feasible] + beta*(vfi.V[feasible] @ vfi.P[j])
print("Activos actuales, ahorro EGM y ahorro VFI", a[i], ap[i, j], discrete[i, j])
np.testing.assert_allclose(discrete[i, j], a[score.argmax()])
np.testing.assert_allclose(vfi.V[i, j], score.max(), atol=1e-8, rtol=0)
```

Con activos de 0.28247 e ingresos de 1, EGM elige 0.29242. VFI mantiene los activos en 0.28247. La elección de VFI satisface la comparación discreta de Bellman incluso cuando la igualdad continua de Euler sugeriría modificar ligeramente el ahorro.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
near = a <= 3
for j in (0, 2, 4):
    axes[0].plot(a[near], ap[near, j], lw=2, label=f"Ingreso {w*np.exp(z[j]):.2f}")
axes[0].plot(a[near], a[near], color="0.4", ls="--", lw=1, label="Sin cambio")
axes[0].set(xlabel="Activos actuales", ylabel="Activos futuros")
axes[1].plot(a[near], ap[near, 2]-a[near], label="EGM", lw=2)
axes[1].plot(a[near], discrete[near, 2]-a[near], label="VFI", marker="o", ms=4)
axes[1].axhline(0, color="0.4", lw=.8)
axes[1].set(xlabel="Activos actuales", ylabel="Ahorro neto con ingresos de 1")
for ax in axes:
    ax.legend(frameon=False)
plt.show()
```

La diagonal de la izquierda separa la acumulación de la reducción de activos. A la derecha se observa que las decisiones discretas pueden dejar la riqueza sin cambios en varios nodos contiguos. La repetición de pequeñas diferencias entre las reglas de ahorro afecta a la distribución estacionaria de la riqueza.

## 3.4. Ejercicios resueltos

**Refinamiento de la malla.** Duplique el número de nodos sin modificar el límite de crédito ni el extremo superior. ¿Disminuye la diferencia en la riqueza media?

```python
fine = source.replace("linspace(0, 1, 120)", "linspace(0, 1, 240)")
for text in (source, fine):
    for method in ("egm", "vfi"):
        sol = dp.solve_mod(text, params=params, method=method)
        print(len(sol.grids["a"]), method, round(sol.mean("a"), 5),
              f'{sol.mean("a(+1)<=1e-10"):.2%}')
```

Con 120 nodos la riqueza media es 2.03475 con EGM y 1.84138 con VFI. Con 240 nodos las medias son 2.02724 y 2.02370. En este ejemplo la brecha se reduce mucho. Las proporciones de hogares restringidos todavía difieren, aproximadamente 11.86% y 11.30%. La coincidencia de una media resulta insuficiente para validar una distribución completa.

**Ahorro precautorio.** Reduzca a 0.10 la desviación estándar de las innovaciones manteniendo fijo el ingreso laboral medio. ¿Por qué ajustar el salario? Al modelar el logaritmo de la eficiencia, cambiar la varianza modifica la media de \(e^z\) aunque la media de \(z\) permanezca constante.

```python
low_risk = source.replace("sigma=0.15", "sigma=0.10")
trial = dp.solve_mod(low_risk, params=params)
adjusted_wage = egm.mean("w*exp(z)") / trial.mean("exp(z)")
safer = dp.solve_mod(low_risk, params={**params, "w": adjusted_wage})
np.testing.assert_allclose(safer.mean("w*exp(z)"), egm.mean("w*exp(z)"), atol=1e-10, rtol=0)
print("Salario ajustado", adjusted_wage)
for sol in (egm, safer):
    print(round(sol.mean("a"), 5), f'{sol.mean("a(+1)<=1e-10"):.2%}')
```

El salario ajustado es aproximadamente 1.03320. Con menos riesgo, los activos medios caen a 0.65650 y la proporción de hogares restringidos aumenta al 20.60%. Acumular menos reservas deja a más hogares en el límite de crédito, aunque los ingresos adversos sean menos extremos.

La tasa de interés permaneció fija en ambos ejercicios. En una economía cerrada un cambio del ahorro agregado puede modificar la tasa y los salarios. El capítulo de [equilibrio con agentes heterogéneos](dp_ha.md) incorpora la producción y el equilibrio de los mercados.

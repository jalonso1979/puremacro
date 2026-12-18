> 🇬🇧 [English](../course_stochastic.md) · 🇪🇸 Español

# 2. ¿Cambia el ahorro del planificador si el riesgo es más persistente?

[Descargar el cuaderno](tutorials/course_stochastic.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Conserve la utilidad logarítmica y la depreciación total del capítulo 1. Ahora el planificador observa la productividad antes de elegir el capital. Un mal año puede decir mucho sobre el siguiente. ¿Debe cambiar la fracción de la producción que ahorra?

## Primero formule una predicción

\[
V(k,z)=\max_{0<k'<zk^\alpha}\{\log(zk^\alpha-k')+\beta\sum_{z'}P_{zz'} V(k',z')\}.
\]

Escriba \(V(k,z)=A_z+B\log k\). La condición de primer orden da \(k'/y=\beta B/(1+\beta B)\). Al igualar coeficientes se obtiene \(B=\alpha(1+\beta B)\). Como cada fila de \(P\) suma uno, el coeficiente es común a ambos estados. La tasa de ahorro exacta es \(\alpha\beta=0.342\) incluso al variar la persistencia. El nivel de ahorro sí cambia con la productividad.

```python
from importlib.resources import files
import numpy as np
import matplotlib.pyplot as plt
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/stochastic_growth.mod")
print(source.read_text())
s = pm.load(source).solve()
y, kp = s.policy("y"), s.policy("k(+1)")
print(s.distribution.sum(axis=0), s.aggregates)
print(np.max(np.abs(kp / y - .342)))
assert np.max(np.abs(kp / y - .342)) < .008
np.testing.assert_allclose(s.mean("k(+1)"), s.mean("k"))
np.testing.assert_allclose(s.mean("y"), s.mean("c") + s.mean("k(+1)"))
```

Cada fila de la política fija el capital y cada columna fija la productividad. El error máximo en la tasa de ahorro ronda 0.007 en esta malla. Las dos últimas pruebas verifican por separado la estacionariedad y la identidad de recursos. Una política incorrecta podría satisfacer ambas.

## Distinga la persistencia de la frecuencia de años malos

Las dos entradas diagonales de \(P\) son \(p\). Cada estado tiene probabilidad de largo plazo de un medio en los tres experimentos. La autocorrelación de primer orden de la productividad es \(2p-1\). Elevar \(p\) prolonga las rachas sin cambiar la distribución incondicional de la productividad.

```python
def experiment(p):
    sol = pm.load(source, params={"persistence": p}).solve()
    np.testing.assert_allclose(sol.distribution.sum(axis=0), [.5, .5])
    return np.sqrt(sol.mean("log(c)^2") - sol.mean("log(c)")**2)

ps = [.50, .90, .98]
sd = [experiment(p) for p in ps]
print(list(zip(ps, sd)))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
for j, z in enumerate([.88, 1.12]):
    ax[0].plot(s.grids["k"], kp[:, j]/y[:, j], label=f"z = {z}")
ax[0].axhline(.342, color="black", ls="--")
ax[0].set(xlabel="Capital", ylabel="Tasa de ahorro", ylim=(.32, .36))
ax[0].legend()
ax[1].plot(ps, sd, "o-", color="#00796b")
ax[1].set(xlabel="Probabilidad de permanecer", ylabel="Desviación estándar de log consumo")
plt.show()
```

La dispersión del logaritmo del consumo sube de 0.130 a 0.173 y luego a 0.185. Una racha de malos años deja poco capital heredado justo cuando la productividad es baja. En la solución continua, itere \(\log k'=\log(\alpha\beta)+\log z+\alpha\log k\) para ver cómo se acumulan los choques. Los pequeños dientes de sierra de la izquierda provienen de las opciones discretas de inversión.

## Ejercicio para verificar la cronología

Con el panel base, estime la probabilidad de permanecer en el mismo estado. ¿Qué dos columnas deben coincidir al desplazar una de ellas un periodo?

```python
panel = s.simulate(3000, periods=15, seed=47, record=["z", "k", "k(+1)", "c"])
np.testing.assert_allclose(panel["k(+1)"][:, :-1], panel["k"][:, 1:])
print((panel["z"][:, 1:] == panel["z"][:, :-1]).mean(), panel["c"].mean())
```

Hay 42,000 pares de observaciones consecutivas. La estimación es cercana a 0.9002. El capital elegido en cada fecha se hereda en la siguiente, así que la igualdad se cumple en cada trayectoria. La media simulada del consumo puede diferir de la estacionaria por variación muestral. En el [capítulo 3](course_consumption.md), un límite al endeudamiento modifica la propia regla de ahorro.

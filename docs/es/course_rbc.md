> 🇬🇧 [English](../course_rbc.md) · 🇪🇸 Español

# 5. ¿Cuánto se consume de una mejora en la productividad?

[Descargar el cuaderno](tutorials/course_rbc.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una sorpresa favorable de productividad eleva el producto de hoy. ¿Conviene
consumir los recursos adicionales o invertirlos? Responderemos con un modelo
de ciclos económicos reales (RBC), cambiaremos la persistencia del choque
y compararemos nuestra simulación con una ejecución de Dynare.

Ejecute cada bloque de Python en orden. PureMacro incluye el modelo y los
datos de referencia. Puede completar la lección sin instalar Dynare.

## 1. Identificar las fechas en el archivo del modelo

El hogar representativo maximiza la utilidad esperada descontada del consumo,
con utilidad logarítmica. La oferta de trabajo es fija. La productividad es
\(e^{a_t}\) y la tasa de depreciación del capital es \(\delta\). Al inicio de
la fecha \(t\), el hogar hereda \(k_{t-1}\). Después de observar la innovación
\(e_t\), elige el consumo y el acervo \(k_t\) que estará disponible para
producir en el período siguiente.

```python
from importlib.resources import files
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from puremacro.dsge import read_mod

folder = files("puremacro.dsge").joinpath("_references/dynare_live")
source = folder.joinpath("rbc.mod")
print(source.read_text())
model = read_mod(source)
print(model.parameter_values)
```

Lea primero las dos últimas ecuaciones del modelo, que determinan la
productividad y el producto actuales. La restricción de recursos reparte
el producto entre consumo e inversión bruta \(i_t\).

\[
a_t=\rho a_{t-1}+e_t,\qquad y_t=\exp(a_t)k_{t-1}^{\alpha},
\qquad i_t=k_t-(1-\delta)k_{t-1}=y_t-c_t .
\]

La primera ecuación es la condición de Euler del hogar,

\[
\frac{1}{c_t}=\beta E_t\left[
  \frac{\alpha \exp(a_{t+1})k_t^{\alpha-1}+1-\delta}{c_{t+1}}\right].
\]

El `k(-1)` de la producción y el `k` sin rezago de la ecuación de Euler
representan acervos distintos. La unidad adicional invertida hoy rinde
mañana. La esperanza condicional está implícita en la ecuación del modelo
estocástico.

## 2. Calcular el estado estacionario de dos maneras

Fije las innovaciones en cero y mantenga constantes los niveles. La
ecuación de Euler determina el producto marginal requerido del capital
instalado. La restricción de recursos da el consumo una vez descontada
la inversión de reposición.

\[
\bar k=\left(\frac{\alpha}{1/\beta-1+\delta}\right)^{1/(1-\alpha)},
\qquad \bar y=\bar k^\alpha,\qquad
\bar c=\bar y-\delta\bar k,\qquad \bar a=0 .
\]

```python
p = model.parameter_values
alpha, beta, delta = p["alpha"], p["beta"], p["delta"]
kbar = (alpha/(1/beta - 1 + delta))**(1/(1-alpha))
ybar = kbar**alpha
analytical = pd.Series(dict(k=kbar, y=ybar, c=ybar-delta*kbar, a=0.))
ss = pd.Series(model.steady())
print(pd.DataFrame({"formula": analytical, "solver": ss}))
np.testing.assert_allclose(ss, analytical[ss.index], atol=1e-10, rtol=0)
static = model.residuals(ss, ss, ss, [0.])
print(np.max(np.abs(static)))
assert np.max(np.abs(static)) < 1e-10
```

Se obtiene un capital de 28.34842, un producto de 3.01533 y un consumo de
2.30662. El bloque `initval` aporta un punto de partida. Para comprobar los
residuos sustituimos la solución en las cuatro ecuaciones.

## 3. Seguir el destino del producto adicional

Introduzca una sorpresa de una desviación estándar, 0.01, en el logaritmo
de la productividad. Fije las innovaciones posteriores en cero. `simulate`
devuelve desviaciones respecto al estado estacionario determinista. Con
`burn=0` el choque ocurre en la fecha cero. La desviación del capital antes
del choque es exactamente cero. La matriz `shocks` ya contiene las
innovaciones en unidades del modelo.

```python
linear = model.solve(order=1, strict=True)
eps = np.r_[.01, np.zeros(39)][:, None]
response = linear.simulate(periods=len(eps), shocks=eps, burn=0)
inherited = response.k.shift(1, fill_value=0.)
investment = response.k - (1-delta)*inherited
np.testing.assert_allclose(response.y, response.c + investment, atol=1e-12, rtol=0)
np.testing.assert_allclose(response.y.iloc[0], .01*ss.y, atol=1e-12, rtol=0)
print(response.head(3))
print(response.c.iloc[0]/response.y.iloc[0], response.k.idxmax())
```

En la fecha de impacto, el producto aumenta 0.030153 unidades. El consumo
absorbe 0.005231 y la inversión bruta 0.024922. El hogar consume **17.35%
del producto adicional**. La desviación del capital alcanza su máximo
catorce períodos después del choque. Mientras la inversión supere la
depreciación, el capital puede seguir creciendo aunque se disipe el efecto
directo sobre la productividad.

```python
fig, (flows, stock) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
flows.plot(response.y, color="#163e61", lw=2, label="Producto")
flows.plot(investment, color="#a64b19", lw=2, ls="--", label="Inversión")
flows.plot(response.c, color="#006d66", lw=2, ls=":", label="Consumo")
flows.set_title("Destino del producto adicional", loc="left")
flows.legend(frameon=False)
stock.plot(response.k, color="#006d66", lw=2)
peak = response.k.idxmax()
stock.scatter(peak, response.k.max(), color="#a64b19", zorder=3)
stock.set_title(f"Capital máximo en la fecha {peak}", loc="left")
for ax in (flows, stock):
    ax.set(xlabel="Períodos desde el impacto", ylabel="Desviación en niveles")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.axhline(0, color="#607180", lw=.8)
plt.show()
```

![El producto y la inversión disminuyen después del impacto y el capital alcanza su máximo en la fecha 14](../assets/course_rbc_es.svg)

*La izquierda muestra flujos por período. La derecha muestra un acervo.
Las escalas verticales difieren. Hacia el final del ejercicio, una inversión
inferior a su nivel estacionario contribuye al retorno del capital al
equilibrio.*

## 4. Buscar asimetrías mediante una perturbación de segundo orden

En un modelo lineal las respuestas a dos choques opuestos se cancelan
exactamente. A segundo orden, la curvatura de la producción y de las
decisiones del hogar puede romper esa simetría. La poda mantiene separados
los componentes de primer y segundo orden. Solo las desviaciones de primer
orden entran en los términos cuadráticos posteriores. Así se evita acumular
potencias de orden superior en la recursión.

```python
quadratic = model.solve(order=2, strict=True)

def pruned_path(innovations):
    simulation = quadratic.simulate(periods=len(innovations), shocks=innovations, burn=0)
    return simulation.to_frame()[ss.index]

baseline = pruned_path(np.zeros_like(eps))
up = pruned_path(eps) - baseline
down = pruned_path(-eps) - baseline
print(pd.DataFrame({"up": up.iloc[0], "down": down.iloc[0],
                    "sum": (up+down).iloc[0]}))
print(baseline.iloc[0])
np.testing.assert_allclose((up+down).y.iloc[0], ss.y*.01**2, atol=1e-12, rtol=0)
```

El producto aumenta 0.030304 ante una buena noticia y cae 0.030003 ante
una mala noticia. La suma es aproximadamente 0.000302. Con capital heredado
fijo, la expansión de segundo orden de \(\exp(a_t)\) predice justamente esa
suma, \(\bar y(0.01)^2\). La simulación con innovaciones nulas incluye
una corrección por riesgo. Al restarla aislamos el efecto de la sorpresa
en cada dirección. Las respuestas corresponden a las innovaciones futuras
elegidas, sin promediar sobre otras historias posibles.

## 5. Reproducir una trayectoria de Dynare y verificar una identidad económica

La referencia instalada contiene 2,500 innovaciones y una trayectoria de
segundo orden con poda en **niveles** obtenida con Dynare 7.0. Respete las
mismas fechas y el orden de las variables. Para recuperar niveles, sume el
estado estacionario a las desviaciones simuladas. Conserve las observaciones
iniciales para esta comparación directa.

```python
with np.load(folder.joinpath("rbc_order2.npz"), allow_pickle=False) as reference:
    shocks = reference["innovations"]
    expected = reference["path"]
    names = list(reference["variable_names"])

levels = pruned_path(shocks) + ss
actual = levels[names].to_numpy()
print(actual.shape, np.max(np.abs(actual - expected)))
np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)

k_lag = levels.k.shift(1, fill_value=ss.k)
resources = levels.c + levels.k - (1-delta)*k_lag - levels.y
production = levels.y - np.exp(levels.a)*k_lag**alpha
print(resources.abs().max(), production.abs().max())
assert resources.abs().max() < 1e-10
```

La discrepancia máxima frente a la referencia de Dynare ronda
\(2\times10^{-13}\) en la ejecución de prueba. La identidad lineal de
recursos se cumple hasta el error de redondeo. Al evaluar la función de
producción no lineal original en la trayectoria aproximada se obtiene un
error máximo cercano a \(4.93\times10^{-4}\). La coincidencia entre
programas y el cumplimiento de las ecuaciones económicas son comprobaciones
distintas. Una perturbación puede reproducir la referencia y conservar un
error de aproximación no lineal.

## Ejercicio resuelto

**Si la noticia es menos persistente, ¿cuánto se consume del producto
adicional?** Reduzca \(\rho\) de 0.90 a 0.50. Anticipe la dirección del
cambio en el consumo y explique qué respuesta de impacto debe permanecer
constante. Después pruebe \(\rho=0.98\).

```python
for rho in (.50, .90, .98):
    alternative = read_mod(source, params={"rho": rho}).solve(order=1, strict=True)
    change = alternative.simulate(periods=len(eps), shocks=eps, burn=0)
    share = change.c.iloc[0]/change.y.iloc[0]
    print(f"rho={rho:.2f}  y(0)={change.y.iloc[0]:.6f}  c(0)/y(0)={share:.2%}")
    np.testing.assert_allclose(change.y.iloc[0], .01*ss.y, atol=1e-12, rtol=0)
```

Las proporciones consumidas en el momento del impacto son **6.66%, 17.35%
y 34.15%**. Los tres experimentos parten del mismo capital y reciben la
misma sorpresa, de modo que el producto inicial aumenta lo mismo. Una noticia
más persistente eleva también el ingreso futuro esperado. El hogar consume
una mayor fracción de inmediato.

Para descubrir cuándo una aproximación local pasa por alto una restricción,
continúe con [trayectorias locales y globales](dsge_paths.md).

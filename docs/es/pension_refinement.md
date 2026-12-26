> 🇬🇧 [English](../pension_refinement.md) · 🇪🇸 Español

# ¿Se mantiene la ganancia de bienestar al refinar la malla de activos?

[Descargar el cuaderno](tutorials/pension_refinement.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Un hogar puede aplazar un año su retiro o aumentar un centavo su ahorro. En el [ejercicio U](pension_transition.md) ambas decisiones eran discretas. Una pequeña variación de los precios podía llevar a muchos hogares al siguiente nodo de ahorro y hacer que la búsqueda se saltara el precio de equilibrio. Aquí mantenemos discreta la decisión de retiro y permitimos que el ahorro varíe de forma continua. ¿Siguen ganando y perdiendo las mismas cohortes?

Instale el paquete de desarrollo o ejecute `python -m pip install -e . matplotlib` en el repositorio. Siga el orden de las celdas. El ejemplo es teórico y las probabilidades se propagan de manera exacta. Los resultados corresponden a la economía especificada.

## 1. Declare la decisión de ahorro

Agregue `saving = continuous;` dentro de `lifecycle; ... end;`. Si omite esa línea, se conserva el método discreto original. En una economía de pensiones ya definida, `model.steady_state(saving="continuous")` aplica el cambio al equilibrio inicial y a las reformas posteriores. En el archivo del ejemplo, la pensión base anual sube de 0.30 a 0.34 para todos en la fecha cero. Observe que el horizonte es más largo.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/pension_continuous.mod")
model = pm.load(source)
base = model.steady_state()
h = base.household
grid = np.asarray(h.model.assets)
j, q = h.policy_index, h.policy_weight
np.testing.assert_allclose(h.saving, (1-q)*grid[j] + q*grid[np.minimum(j+1, len(grid)-1)])
print(h.model.explain())
print(h.profile()[["assets", "saving", "exit_assets", "upper_mass"]].head())
```

Si el saldo \(a'\) cae entre dos nodos, el peso del nodo de la derecha es \(q=(a'-a_j)/(a_{j+1}-a_j)\). El hogar adquiere hoy \(a'\) unidades del activo. El algoritmo interpola linealmente el valor de continuación y reparte la probabilidad del periodo siguiente entre esos mismos nodos. Así se conserva la riqueza media, aunque pueden cambiar los momentos de orden superior. En el extremo superior de la malla, el índice corresponde al último nodo y el peso es cero. Use `h.saving` para consultar los niveles de ahorro.

Sea \(b\) la pendiente del valor de continuación en cada segmento, incluido el descuento por tiempo y supervivencia. Para \(b>0\), un máximo interior satisface

\[
c=b^{-1/\gamma},\qquad n=\min\{1,(w_{\rm net} b/\chi)^{1/\nu}\}.
\]

Los pensionados trabajan cero horas. Una vez que verifica si el hogar ya puede solicitar la pensión, el algoritmo compara los máximos interiores factibles y los óptimos de frontera en toda la malla. La opción de aplazar la solicitud puede hacer que la función de valor pierda concavidad. En ese caso, detenerse en la primera raíz puede llevar a descartar una solución mejor.

## 2. Verifique por separado el equilibrio de los mercados y la condición terminal

En la fecha inicial, los hogares ya tienen activos y derechos de pensión adquiridos. Al final del horizonte, el algoritmo compara el capital y el principal de las herencias con sus valores en el equilibrio estacionario final. También calcula la distancia de variación total entre las distribuciones de cada edad y las correspondientes distribuciones estacionarias, y toma la mayor. Que hoy se cumpla la restricción presupuestaria no basta para justificar los precios que se imponen a partir de la fecha terminal.

```python
try:
    base.transition(.34, periods=28)
except ValueError as exc:
    if "terminal error" not in str(exc):
        raise
    print(exc)
else:
    raise AssertionError("Recheck the short-horizon benchmark")
```

Con 121 nodos y 28 periodos, el error terminal es de aproximadamente 0.0071 y el límite es 0.000001. Al extender el horizonte a 84 periodos, el error se reduce a unos 0.000000041. Mantener la misma tolerancia permite comparar las dos pruebas.

## 3. Mida las diferencias entre mallas

La siguiente celda resuelve dos transiciones completas. Use `nodes=[81, 121, 161, 241, 321]` para reproducir la comparación más amplia. Agregue `periods=[28, 84]` para evaluar a la vez la malla y el horizonte. Cada fila conserva los diagnósticos de la solución o el motivo por el que falló la búsqueda. Si alguna búsqueda falla, la clasificación queda sin resolver. Sólo se comparan las fechas de entrada comunes a todos los horizontes.

```python
study = model.robustness(nodes=[81, 241])
print(study.runs[["cleared", "market_error", "tail_error", "entrant_cev", "oldest_cev"]])
assert study.complete
ranges = study.ranges(band=.01)
print(ranges.loc[[-13, -4, -3, 0, 5]])
assert ranges.loc[-3, "direction"] == "unresolved"
assert ranges.loc[0, "direction"] == "loss"
assert ranges.loc[-13, "direction"] == "gain"

fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
for (_, nodes, _), values in study.cohorts.items():
    ax.plot(values.loc[-13:5], marker=".", label=f"N = {nodes}")
ax.axhline(0, color="0.35", lw=.8)
ax.set(xlabel="t₀", ylabel="CEV (%)", xticks=[-13, -10, -7, -4, -3, 0, 5])
ax.legend()
plt.show()
```

El eje horizontal indica el año de entrada respecto al anuncio. Un valor de −3 corresponde a un hogar que entró hace tres años, a los 58 años. La banda alrededor de cero se expresa en puntos porcentuales del equivalente en consumo para los años que faltan. Para clasificar el resultado como ganancia o pérdida, las estimaciones de todas las mallas deben quedar fuera de la banda y del mismo lado de cero.

| Nodos de activos | 71 años | 61 años | 58 años |
|---:|---:|---:|---:|
| 81 | +6.431 | +0.091 | −2.719 |
| 121 | +6.400 | +0.052 | −2.785 |
| 161 | +6.383 | +0.004 | −2.833 |
| 241 | +6.390 | −0.047 | −2.896 |
| 321 | +6.384 | −0.079 | −2.937 |

**A los 61 años, el signo del cambio en el bienestar sigue sin resolverse.** En todas las mallas gana la cohorte de mayor edad y pierden quienes entran hoy. Con 241 nodos, extender el horizonte a 112 periodos deja sin cambios hasta el sexto decimal los resultados de impacto y el bienestar de quienes entran en la fecha cero. La comparación permite evaluar la sensibilidad de los resultados. No demuestra la unicidad del equilibrio ni la convergencia en el límite.

## 4. Mantenga fijas las fechas del anuncio y de la entrada en vigor

Ahora el mismo aumento entra en vigor en la fecha 2. Con `protect=True`, quienes solicitaron la pensión antes de esa fecha conservan la base anterior. En este caso, eso significa que se quedan sin el aumento. Compare las solicitudes del año 1 y el bienestar restante de quienes entran hoy bajo las dos reglas.

```python
for keep_old in (False, True):
    path = base.transition(.34, periods=84, start=2, protect=keep_old)
    print(keep_old, path.path.claims.iloc[:3].round(4).to_list(),
          round(path.cohorts.loc[0, "cev_percent"], 4))
```

Con 121 nodos, conservar la base anterior reduce las solicitudes del año 1 de 0.835 a 0.582 por entrante. Para quienes entran hoy, el cambio en el bienestar pasa de −0.972 % a +0.342 %. Menos pensionados reciben el aumento y esperar para solicitar la pensión resulta más atractivo. El impuesto y los precios de los factores se ajustan a medida que cambian las decisiones de los hogares.

A continuación, [compare hogares con distintos factores de descuento y riesgos empresariales](business_risk.md).

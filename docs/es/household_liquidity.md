> 🇬🇧 [English](../household_liquidity.md) · 🇪🇸 Español

# ¿Cambia la posición de una familia al medir la liquidez de otra manera?

[Descargar el cuaderno](tutorials/household_liquidity.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Suponga que el quintil superior posee el 85% de los saldos en cuentas de cheques. ¿Siguen en ese quintil las mismas familias al incluir el ahorro? La [Encuesta de Finanzas de los Consumidores](https://www.federalreserve.gov/econres/scfindex.htm) permite ordenar de varias maneras a las mismas familias dentro de cada encuesta trienal. Este ejercicio usa respuestas públicas de 2004 a 2022. Funciona sin conexión después de ejecutar `python -m pip install -e . matplotlib` en la versión de desarrollo.

## 1. Separe la muestra de la definición

Parta de las respuestas directas sobre cuentas de cheques y alimentos para el hogar del [capítulo sobre consumo](incidence_comparison.md). Para comparar los ordenamientos, exija que las mismas familias proporcionen información utilizable sobre ahorro y certificados de depósito (CD), incluidas las declaraciones de que no poseen esas cuentas.

```python
from puremacro.models.observed_consumption import scf_profile
from puremacro.models.household_liquidity import liquidity_profile, liquidity_overlap

base = scf_profile(2022)
checking = liquidity_profile(2022, measure="checking")
deposits = liquidity_profile(2022)
with_cd = liquidity_profile(2022, measure="deposits_cd")
waves = liquidity_profile().groupby(level="year").first()
print(waves[["households", "checking_sample", "retained", "retained_weight"]])
assert waves.retained.sum() == 17948
```

El filtro original conserva 21,516 de las 38,053 observaciones familiares de siete encuestas. Con el nuevo filtro quedan 17,948. La cobertura ponderada varía del 45.06% al 52.90% entre encuestas. En 2022, exigir respuestas sobre ahorro y CD reduce la muestra de 2,518 a 2,097 de las 4,595 familias. Las seleccionadas representan el **48.59%** del peso total de la encuesta. Los resultados están condicionados a esa selección.

## 2. Compare tres definiciones del saldo bruto

| Argumento | Conceptos incluidos | Dificultad de medición |
|---|---|---|
| `checking` | Cuentas de cheques, incluidas las de mercado de dinero usadas para girar cheques | Las familias pueden tener ahorros importantes en otras cuentas. |
| `deposits` | Cheques más las categorías públicas de ahorro 1, 4, 6 y 12 | Incluye ahorro tradicional, mercado de dinero, cuentas de socios y cuentas de tasa variable. Algunas categorías se agrupan por confidencialidad. |
| `deposits_cd` | La medida anterior más la pregunta sobre CD | Los plazos y las penalizaciones por retiro pueden limitar el acceso. |

Son aproximaciones en dólares corrientes. Se excluyen el efectivo, las deudas, los valores fuera de estas cuentas y las pensiones. Los códigos públicos pueden incluir cuentas extranjeras o informales y saldos con transferencias automáticas. La pregunta sobre CD puede incluir reportos. Ninguna de estas definiciones mide la riqueza líquida neta.

Cada ordenamiento asigna el 20% del peso retenido a cada quintil. El denominador de `balance_share` es el saldo total según cada definición. El de `food_share` es siempre el mismo gasto anualizado en alimentos para el hogar en la muestra común. Al tener quintiles de igual peso, el promedio de sus cinco medias recupera la media total.

```python
import pandas as pd
import numpy as np

panels = {"checking": checking, "deposits": deposits, "deposits_cd": with_cd}
top = pd.DataFrame({key: table.loc[5] for key, table in panels.items()}).T
print((100 * top[["balance_share", "food_share"]]).round(2))

for table in panels.values():
    np.testing.assert_allclose(table.mass, 0.2)
    np.testing.assert_allclose(table.mean_food.mean(), checking.mean_food.mean())

selection = checking.food_share.loc[5] - base.food_share.loc[5]
ranking = deposits.food_share.loc[5] - checking.food_share.loc[5]
print(100 * selection, 100 * ranking)
```

En 2022 el quintil superior poseía el 85.42% del saldo en cheques, el 84.63% de los depósitos ampliados y el 85.36% de la medida con CD, cada uno según su propio ordenamiento. Las participaciones en el gasto en alimentos fueron del 25.67%, el 24.77% y el 24.08%, respectivamente.

Las dos últimas cifras de la celda descomponen el cambio en la participación del quintil superior en el gasto. Conservar la definición de cheques y cambiar la muestra reduce su participación cerca de 0.08 puntos porcentuales. Ordenar la muestra común por depósitos la reduce otros 0.91 puntos. Ninguna familia cambió su gasto durante esta comparación.

## 3. Averigüe quién pertenece a cada grupo

```python
for key in ["deposits", "deposits_cd"]:
    bounds = liquidity_overlap(2022, measure=key)
    print(key)
    print((100 * bounds).round(2))
    assert (bounds.overlap_lower <= bounds.overlap_upper).all()

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
for q in (1, 3, 5):
    group = liquidity_overlap().xs(q, level="quintile")
    ax.plot(group.index, group.overlap_lower * 100, "o-", label=f"Q{q}")
    ax.fill_between(group.index, group.overlap_lower * 100,
                    group.overlap_upper * 100, alpha=0.18)
ax.set(xticks=waves.index, ylim=(0, 100), ylabel="Peso compartido del quintil (%)")
ax.legend(ncols=3)
plt.show()
```

Solo el **67.43%** del peso del quintil superior de cheques en 2022 también pertenece al quintil superior de depósitos. Al añadir los CD, la cifra baja al 65.72%. En el quintil inferior, el 88.87% del peso original permanece en ese quintil con cualquiera de las dos definiciones ampliadas. Las líneas muestran las cotas inferiores para los depósitos. El sombreado cubre la diferencia entre cotas.

Los empates en las fronteras reciben ponderadores fraccionarios. Para una familia de peso \(w\), sean \(a\) y \(b\) las partes asignadas al mismo número de quintil en cada ordenamiento. El peso compartido está entre \(\max(0,a+b-w)\) y \(\min(a,b)\). Sume cada cota sobre todas las familias y divida por el peso del quintil de cheques. Para el cuarto quintil en 2022 se obtiene un intervalo del 40.00% al 40.16%. Estas cotas corresponden a la asignación fraccionaria en cada grupo. La incertidumbre muestral requiere analizar por separado el diseño de la encuesta.

**Ejercicio.** Compare 2007 y 2019. ¿La definición que genera la mayor concentración de saldos también da la mayor participación del quintil superior en alimentos? Explique cómo cambian la composición del grupo y el denominador. Cada comparación se hace dentro de una encuesta. Los cortes transversales no identifican los cambios de una misma familia entre años ni su respuesta de gasto a una sorpresa monetaria.

## Reproduzca la selección

Consulte los manuales de [2004](https://www.federalreserve.gov/econres/files/codebk2004.txt) y [2022](https://www.federalreserve.gov/econres/files/codebk2022.txt) para identificar cambios en la agrupación de códigos públicos. Los enlaces y conteos de exclusiones por año aparecen en `deposits.attrs["sources"]["waves"]`.

- Cuente cada `YY1` una vez y promedie sus cinco ponderadores `X42001`. Exija respuestas directas (`J=0`) en todos los campos aplicables y saltos previstos (`X=0, J=1`) en los demás. Todas las respuestas seleccionadas y sus códigos deben coincidir en las cinco copias. Los datos públicos conservan el redondeo.
- Para quienes tienen cuentas de ahorro (`X3727=1`), exija que coincidan los conteos `X3728=X6755` de una a seis. Excluya salidas anticipadas y saldos restantes agrupados (`X8473` y `X3765`) porque no es posible distinguir los tipos adicionales. Verifique tipo y saldo de cada cuenta activa, incluso si queda fuera del indicador. Los seis pares van de `X3732/X3730` a `X3762/X3760` en pasos de seis. Un saldo declarado de −1 significa cero. Solo se suman las categorías 1, 4, 6 y 12.
- Para tenedores de CD (`X3719=1`), exija un saldo positivo declarado en `X3721`. Las familias que declaran no tener cuentas en una categoría aportan cero en ella una vez verificados los saltos. Ningún monto faltante se sustituye por cero.

Guarde los archivos completos de Stata y los manuales correspondientes en `RAW`. En la raíz del repositorio ejecute `python tools/reference_validation/household_liquidity.py --raw RAW --check-incidence`. El programa comprueba las fuentes y la muestra original, vuelve a calcular las participaciones por una vía independiente invirtiendo el orden de las filas y verifica los agregados byte por byte. El paquete solo incluye cuadros agregados y registros de las fuentes.

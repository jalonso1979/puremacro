> 🇬🇧 [English](../dp_sensitivity.md) · 🇪🇸 Español

# 11. Diferenciar un programa dinámico resuelto

[Descargar el cuaderno](tutorials/dp_sensitivity.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Si aumenta la prestación por desempleo, ¿cuánto debe subir el impuesto sobre la nómina? En uno de los equilibrios del [modelo de búsqueda](dp_decisions.md), el impuesto **baja**. El número de personas que buscan trabajo intensamente cambia lo suficiente para ampliar la base tributaria. En este tutorial calculamos esa respuesta, calibramos dos parámetros con momentos ilustrativos y elegimos una prestación en una rama del equilibrio.

Ejecute los bloques de Python en orden. Cada uno usa [declaraciones de programación dinámica](dp_modfiles.md) incluidas en el paquete. Las derivadas miden cambios locales por **una unidad** del parámetro. Para aproximar el efecto de pasar de 0.60 a 0.61 multiplique la derivada por 0.01.

## 1. Elegir el equilibrio económico

En el modelo de búsqueda el salario es uno y la prestación es 0.60. Los desempleados eligen entre dos intensidades de búsqueda. El empleo de hoy determina la recaudación y el esfuerzo modifica la probabilidad de empleo de mañana. Revise los equilibrios antes de elegir un índice. La enumeración los ordena por precio ascendente y empieza en cero.

```python
from importlib.resources import files

import numpy as np
from scipy.optimize import brentq
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("search.mod").read_text()
print(dp.solve_mod(source).summary())

results = []
for i in range(3):
    r = dp.differentiate_mod(source, wrt=["b", "cost", "sep"], equilibrium=i)
    results.append(r)
    print(i, r.mixed, r.levels["tax"], r.jacobian.loc["tax", "b"])
np.testing.assert_allclose([r.jacobian.loc["tax", "b"] for r in results],
                           [1/7, -1., 1/2], atol=1e-12)
```

| Rama | Impuesto | Respuesta a la prestación | Interpretación |
|---|---:|---:|---|
| 0 | 0.085714 | +0.142857 | Todos los desempleados buscan intensamente. |
| 1 | 0.188421 | −1.000000 | Las intensidades se ajustan para mantener la indiferencia. |
| 2 | 0.300000 | +0.500000 | Todos eligen el esfuerzo bajo. |

En las ramas puras un cambio pequeño de la prestación deja intactas las decisiones discretas. La respuesta del impuesto es la razón entre desempleados y ocupados. En la rama mixta la diferencia entre el valor de estar empleado y el de estar desempleado debe compensar el costo del esfuerzo. Para mantener esa diferencia, si la prestación aumenta un centavo, el salario neto también debe subir un centavo.

## 2. Separar el comportamiento de los cambios de composición

Las filas de `jacobian` contienen los resultados y las columnas los parámetros. Aquí `mu[0]` es el desempleo, `pi[0,1]` es la probabilidad condicional de búsqueda intensa entre los desempleados y `Search` es el producto de ambas cantidades.

```python
mixed = results[1]
print(mixed.jacobian.loc[["tax", "L", "Search", "mu[0]", "pi[0,1]", "E[V]"]])
print(mixed.condition_number, mixed.residual)
print(mixed.within_state.loc["Search", "b"], mixed.composition.loc["Search", "b"])
np.testing.assert_allclose(mixed.within_state + mixed.composition,
                           mixed.jacobian.loc[mixed.composition.index], atol=1e-12)

L = mixed.levels["L"]
direct = (1-L)/L
composition = -.60 * mixed.jacobian.loc["L", "b"] / L**2
print(direct, composition, direct + composition)
```

En la rama mixta la respuesta de la probabilidad de esfuerzo alto es +4.4415 y la del desempleo es −1.2684. La fracción de **toda la población** que busca intensamente tiene una respuesta de +1.06145 por cambios de comportamiento con ponderaciones fijas y de −0.30044 por cambios en las ponderaciones. La suma es +0.76101.

Del presupuesto equilibrado se obtiene \(\tau=b(1-L)/L\). Su respuesta directa con empleo fijo es +0.31404 y el cambio en la base tributaria aporta −1.31404. La suma es −1. Se comparan equilibrios dentro de una rama. El cálculo no predice qué rama elegirá la economía después de una reforma.

### ¿Vale la derivada para una reforma grande?

Vuelva a resolver el modelo para un intervalo de prestaciones. Clasifique el equilibrio por la conducta de búsqueda observada. El índice puede cambiar cuando desaparecen otros equilibrios. La línea discontinua prolonga la predicción de la rama mixta desde 0.60.

```python
import matplotlib.pyplot as plt

benefits = np.linspace(.45, .75, 31)
branches = np.full((3, len(benefits)), np.nan)
for j, b in enumerate(benefits):
    eq = dp.solve_mod(source, params={"b": b})
    for e in eq.equilibria:
        group = 1 if e.mixed else (0 if e.action_probabilities[0][1] > .5 else 2)
        branches[group, j] = e.price

prediction = mixed.levels["tax"] + mixed.jacobian.loc["tax", "b"] * (benefits - .60)
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.plot(benefits, prediction, "--", color="#8b93a1", label="Extrapolación local")
labels = ["Esfuerzo alto", "Mixto", "Esfuerzo bajo"]
for row, label, color in zip(branches, labels, ["#006c72", "#934592", "#b54a21"]):
    ax.plot(benefits, row, ".-", color=color, label=label)
ax.set(xlabel="Prestación por desempleo", ylabel="Tasa del impuesto sobre la nómina")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.25))
fig.tight_layout()
plt.show()
assert np.isnan(branches[1, -1])
np.testing.assert_allclose(branches[2, -1], .375)
```

**Ejercicio**. Con una prestación de 0.75 la línea discontinua predice un impuesto de 3.84%. El único equilibrio en el intervalo declarado tiene un impuesto de 37.5%. Explique la brecha a partir de la probabilidad de búsqueda. Repita con 0.61. La predicción local es exacta en la rama mixta de este ejemplo porque el impuesto es una función afín.

## 3. Calibrar dos parámetros con dos momentos

Suponga que una economía hipotética tiene una tasa de desempleo del 24% y que el 25% de los desempleados busca con intensidad alta. Fije la prestación y el factor de descuento. El paso de Newton utiliza las derivadas de ambos momentos respecto al costo del esfuerzo y la probabilidad de separación.

```python
inputs = ["cost", "sep"]
moments = ["mu[0]", "pi[0,1]"]
target = np.array([.24, .25])
theta = np.array([.30, .10])
for iteration in range(5):
    r = dp.differentiate_mod(source, wrt=inputs,
                             params=dict(zip(inputs, theta)), equilibrium=1)
    assert r.mixed
    mismatch = r.levels.loc[moments].to_numpy() - target
    print(iteration, theta, np.max(abs(mismatch)))
    if np.max(abs(mismatch)) < 1e-10:
        break
    theta -= np.linalg.solve(r.jacobian.loc[moments].to_numpy(), mismatch)
assert np.max(abs(mismatch)) < 1e-10
```

El costo del esfuerzo es aproximadamente 0.29630 y la probabilidad de separación 0.10263. Es una calibración exactamente identificada con objetivos ficticios. En un ejercicio empírico, examine la incertidumbre de los momentos, las unidades y el condicionamiento del jacobiano de dos por dos de los momentos elegidos. Un sistema de equilibrio bien condicionado por sí solo no garantiza la identificación de los dos parámetros. Si un paso sale de la región admisible o pierde la rama elegida, reduzca el paso y revise la interpretación económica.

## 4. Elegir la prestación en un modelo de capacitación con tres estados

En `training_insurance.mod` los desempleados pueden capacitarse para aumentar la probabilidad de acceder a un empleo calificado. Los otros dos estados pagan 1 y 1.6. Un impuesto proporcional sobre la nómina financia las prestaciones. Los hogares tienen utilidad logarítmica y pagan el costo de capacitación en unidades de utilidad. El intervalo de precios inicial [0, 0.34] selecciona una solución con impuesto bajo. Evaluamos el valor esperado de por vida de un hogar extraído de la distribución estacionaria propia de cada política, `E[V]`.

```python
insurance = examples.joinpath("training_insurance.mod").read_text()
base = dp.differentiate_mod(insurance, wrt=["effect", "b"])
print(base.levels[["U", "tax", "Y", "Up"]])
print(base.jacobian.loc[["U", "tax", "Y", "Up"]])
print(base.within_state.loc["Up", "effect"], base.composition.loc["Up", "effect"])

def slope(b):
    result = dp.differentiate_mod(insurance, wrt="b", params={"b": b})
    assert result.levels["pi[0,1]"] == 1.
    return result.jacobian.loc["E[V]", "b"]

optimum = brentq(slope, .60, .95)
print(optimum, slope(optimum))
np.testing.assert_allclose(optimum, base.levels["Y"], atol=1e-10, rtol=0)
```

Un aumento de 0.01 en la eficacia de la capacitación reduce el desempleo en aproximadamente 0.00484 y la tasa impositiva en 0.00506 a primer orden. La medida de movilidad ascendente `Up` promedia el evento de que la categoría del próximo periodo supere a la actual. Su derivada incorpora tanto los cambios en las probabilidades de transición como los cambios en la población de cada estado.

La pendiente del bienestar se anula en **0.908285** en la rama donde se capacitan los desempleados. Hay una comprobación independiente. Con decisiones fijas, el desempleo \(U\) y la nómina bruta \(Y\) permanecen constantes respecto a \(b\). El presupuesto exige \(\tau=bU/Y\). La parte del bienestar corriente estacionario que depende de la prestación es

\[
U\log b + (1-U)\log(1-bU/Y).
\]

Su segunda derivada es negativa y alcanza el máximo en \(b=Y\). Esto explica la comprobación del código. El objetivo compara economías estacionarias y excluye el bienestar durante la transición.

### Examinar otro intervalo de precios

```python
high_tax = insurance.replace("[0,.34]", "[.40,.70]")
for text in (insurance, high_tax):
    r = dp.differentiate_mod(text, wrt="b", params={"b": optimum})
    print(r.levels[["tax", "U", "pi[0,1]", "E[V]"]])
    print(r.policy_gap, r.jacobian.loc["E[V]", "b"])
```

Para la misma prestación, las dos soluciones tienen tasas impositivas cercanas a 0.29508 y 0.55375. En la solución con impuesto alto nadie se capacita. La prestación óptima en una rama puede dejar de serlo en otra. En un modelo categórico el método escalar busca una raíz de la condición de equilibrio en el intervalo indicado. Examinar dos intervalos permite demostrar multiplicidad sin establecer una lista exhaustiva de equilibrios.

## 5. Diferenciar una decisión continua junto a otra discreta

En `training.mod` la búsqueda es continua y la capacitación es discreta. Un trabajador calificado no mejora sus probabilidades futuras con esfuerzo adicional. Con búsqueda nula el costo marginal también es cero y la cota inferior se cumple con igualdad y multiplicador nulo. El diferenciador advierte de este caso por prudencia. Para observar una cota estrictamente activa, añada un pequeño costo lineal al esfuerzo en una **calibración distinta**.

```python
training = examples.joinpath("training.mod").read_text()
try:
    dp.differentiate_mod(training, wrt="benefit")
except dp.ModelSpecError as error:
    print(error)

strict = training.replace("effort_cost*search^2/2", "effort_cost*search^2/2 - .01*search")
r = dp.differentiate_mod(strict, wrt=["benefit", "effort_cost", "fee"])
print(r.levels[["u[0]", "u[1]", "u[2]"]])
print(r.jacobian.loc[["u[0]", "u[1]", "u[2]", "unemployment"]])
assert r.jacobian.loc["u[0]", "benefit"] < 0.
```

La búsqueda es aproximadamente 0.51285 para los desempleados, 0.12088 en los empleos básicos y cero en los calificados. En el modelo modificado, un aumento de 0.01 en la prestación reduce la búsqueda de los desempleados en cerca de 0.00578. La derivada de la decisión en la cota estrictamente activa del empleo calificado es cero.

## Cómo funciona el cálculo

El método resuelve una vez el modelo base. La diferenciación automática en modo directo propaga derivadas a través de la calibración, los pagos, las probabilidades de transición, las esperanzas sobre estados futuros y la condición de equilibrio. Fijado el soporte de la política, sea \(x\) el vector de valores, masas poblacionales y, cuando corresponda, precio de equilibrio y probabilidad interior de mezcla. Las ecuaciones \(F(x,\theta)=0\) incluyen una igualdad de Bellman por estado, la estacionariedad con una fila sustituida por la condición de masa unitaria, el equilibrio del mercado y la indiferencia en caso de mezcla. El código resuelve

\[
F_x\,\frac{dx}{d\theta}=-F_\theta.
\]

Las derivadas incluyen los efectos del cambio de precio y de la distribución estacionaria. En los problemas continuos admitidos el objetivo condicional es cuadrático. El código recupera los coeficientes exactos del polinomio, diferencia el máximo interior o mantiene fija una cota estrictamente activa y contrasta la decisión óptima con la solución numérica.

### Interpretar los diagnósticos y los límites

- `levels` y `jacobian` incluyen los nombres del precio y los agregados, `E[V]`, los valores `V[i]`, las masas `mu[i]`, las probabilidades condicionales `pi[i,a]` y, cuando corresponda, las decisiones continuas `u[i]`. Las celdas se ordenan según la declaración y el último choque exógeno varía más rápido. Los índices de las acciones siguen el orden declarado. Cuando se elige libremente el estado futuro, el índice conjunto es el índice discreto multiplicado por el tamaño de la malla más el índice del estado futuro.
- `within_state` incorpora los efectos directos, el ajuste de precios, las decisiones y las probabilidades de transición con masas actuales fijas. `composition` mantiene fijos los resultados condicionales y cambia las masas. Su suma da la derivada del agregado.
- `policy_gap` es la pérdida mínima que ocasiona elegir una acción factible fuera del soporte óptimo. Es infinita cuando no existe tal acción. Los casi empates, las probabilidades que alcanzan los extremos y las cotas débiles pueden invalidar una derivada. Vuelva a resolver a ambos lados del punto y compare los soportes.
- `condition_number` mide el condicionamiento del jacobiano de equilibrio sin reescalar y depende de las unidades. `residual` comprueba los niveles y las ecuaciones diferenciadas, incluida la fila de estacionariedad omitida. Se rechazan sistemas singulares, números de condición superiores a \(10^{10}\) y residuos mayores de \(10^{-7}\). Para cambios económicamente importantes compare siempre con soluciones completas cercanas.
- Use una malla estacionaria en NumPy con un estado endógeno, mallas y cadenas exógenas fijas y a lo sumo un precio de equilibrio. Se admiten decisiones libres, leyes deterministas y sorteos de Bernoulli o categóricos. Solo los modelos categóricos pueden añadir una decisión continua acotada, con pago estrictamente cóncavo y cuadrático y probabilidades afines en la decisión. El sistema denso admite hasta 256 celdas de estado, 65,536 pares estado-acción y 64 parámetros escalares.
- Las asignaciones de calibración propagan las derivadas a los parámetros dependientes. Los valores explícitos en `params` sustituyen sus asignaciones. Las mallas, los intervalos y los procesos exógenos deben ser independientes de los parámetros solicitados. La interpretación local supone que las leyes declaradas siguen siendo válidas en un entorno abierto. EGM, HJB, los horizontes finitos y la enumeración general de equilibrios mixtos quedan fuera de esta interfaz.

> 🇬🇧 [English](../dp_portfolio.md) · 🇪🇸 Español

# B. ¿Con qué precisión puede un hogar ajustar dos activos?

[Descargar el cuaderno](tutorials/dp_portfolio.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Un hogar puede tener bonos líquidos y un activo ilíquido de mayor rendimiento. Mover dinero hacia o desde la segunda cuenta cuesta recursos. Cerca de cero riqueza líquida, un pequeño error en la regla de ahorro puede ser costoso. Resolvemos el problema estacionario de dos activos con el método de la malla endógena (EGM) y medimos la precisión de la política entre nodos.

```python
from importlib.resources import files
import numpy as np
import matplotlib.pyplot as plt
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/portfolio.mod")
print(source.read_text())
```

## Reconstruya el presupuesto en ambas fechas

Escriba \(R_i=1+r_i\). El depósito \(d=a'-R_a a\) excluye los intereses. El costo \(\chi(d,a)\) del archivo crece con la magnitud del depósito. Cada unidad adicional ahorrada en la cuenta ilíquida cuesta \(1+\chi_d\) unidades de consumo. En la cuenta líquida cuesta una.

\[
c=R_a a+R_b b+wz-a'-b'-\chi(d,a),\qquad
M'=\beta(c/c')^\gamma .
\]

Interpole sólo las dos decisiones de activos. Para cada productividad posible de mañana evalúe ambas decisiones de nuevo en la cartera elegida y reconstruya el consumo. Las brechas marginales son

\[
G_b=1-E[M'R_b],\qquad
G_a=1+\chi_d-E\left[M'\left(R_a(1+\chi_d')+\frac{\chi_1\chi'}{a'+\bar a}\right)\right].
\]

El último término refleja el menor costo de hacer el depósito de mañana al heredar una cuenta mayor. Cada brecha debe ser cero en una elección interior. En el límite de endeudamiento se permite una brecha positiva porque reducir la tenencia es inviable. Alcanzar el tope artificial de la malla requiere verificar el dominio por separado.

## ¿Puede converger el algoritmo a una política imprecisa?

Fije la prueba antes de elegir el método. Reserve 323 pares de riqueza en cada uno de dos estados de ingreso y exija una violación máxima de 0.01. Primero reproduzca un error plausible. Durante cuatro rondas, divida los intervalos que contienen los centros de celda actuales con mayor error.

```python
pairs = np.stack(np.meshgrid(np.linspace(.1, 38, 19),
                             np.linspace(.05, 9.95, 17)), axis=-1).reshape(-1, 2)
old = dp.refine_portfolio(source, pairs, strategy="midpoint", max_rounds=4)
print(old.history[["cells", "iterations", "midpoint_worst"]])
row = old.audit.loc[old.audit.violation.idxmax()]
print(row[["illiquid", "liquid", "next_liquid", "gap_liquid", "gap_illiquid"]])
assert old.solution.raw.converged and not old.accepted
```

El mayor error en los centros baja de 0.0717 a 0.0197 y luego sube a 0.0269. En el peor estado reservado el hogar tiene poca riqueza líquida. Compra unas 0.0347 unidades de bonos. El costo marginal supera el beneficio descontado en 0.0263 unidades de consumo. La elección es interior, por lo que la brecha positiva viola la condición de optimalidad.

## ¿Qué intervalo necesita otro nodo?

Un error de Euler en la cartera actual puede provenir de interpolar en la elección de mañana. El método adaptativo verifica los nodos y, dentro de cada intervalo, las fracciones 1%, 25%, 50%, 75% y 99%. Cruzar estas muestras en ambos ejes incluye bordes y esquinas. Cada error puede motivar una división en el intervalo de hoy o en el de mañana. Este último recibe más peso cerca del centro, donde la interpolación lineal es más sensible a la curvatura. El peso sólo afecta la prioridad. La aceptación siempre utiliza las violaciones sin ponderar.

Mantenga los límites originales de activos y las cuatro rondas. En el punto superior de la malla líquida, ¿querría el hogar comprar todavía más bonos?

```python
fixed = dp.refine_portfolio(source, pairs, max_rounds=4)
edge = dp.audit_portfolio(fixed.solution, [[0, 10]])
print(edge[["productivity", "next_liquid", "gap_liquid", "upper_grid"]])
```

Con ingreso alto el hogar alcanza 10 y la brecha líquida ronda −0.0192. Un bono adicional ofrecería un beneficio descontado mayor que su costo. Refinar los intervalos o exigir más precisión en la iteración no permite al hogar rebasar un techo numérico.

## Amplíe el dominio y verifique el resultado

Solicite dos nodos adicionales por encima de cada máximo original, separados por la amplitud del último intervalo de cada eje. Se conservan los nodos iniciales, las cotas inferiores, las preferencias y los precios. Todas las celdas nuevas entran en las pruebas internas y en el presupuesto computacional. Los pares reservados originales siguen siendo los mismos. El límite predeterminado es de doce rondas. Compare la cuarta ronda adaptativa con ambos dominios antes de interpretar la ronda final.

```python
r = dp.refine_portfolio(source, pairs, guard_nodes=2, audit_tol=.01, strict=True)
print(fixed.history.iloc[3][["cells", "worst", "top_mass"]])
print(r.history.to_string(index=False))
print(r.solution.aggregates, r.audit.violation.max())
print(r.audit[["on_grid", "tested_probe", "upper_grid"]].sum())
print(dp.audit_portfolio(r.solution, [[0, 10]])[["productivity", "next_liquid"]])
assert r.accepted and not r.audit[["on_grid", "tested_probe", "upper_grid"]].any().any()
```

La elección con ingreso alto en el antiguo techo es de unos 10.029 bonos. Diez rondas dan 29 nodos por eje y 1,682 estados de riqueza e ingreso. La mayor brecha en los centros es 0.00538. Entre las 57,122 pruebas internas finales, el máximo es 0.00959. Las 646 filas reservadas pasan con un máximo de 0.00477. Los indicadores de coincidencia confirman que ninguna coincidió con nodos finales ni con pares examinados antes.

```python
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
h = r.history
ax[0].semilogy(h.cells, h.worst, "o-", label="Todos los puntos")
ax[0].semilogy(h.cells, h.midpoint_worst, "s-", label="Centros")
ax[0].axhline(.01, color="black", ls="--", label="Tolerancia")
ax[0].set(xlabel="Estados de activos e ingreso", ylabel="Violación máxima")
ax[0].legend()
low = r.audit.query("productivity == .5")
im = ax[1].scatter(low.illiquid, low.liquid, c=low.violation, marker="s", cmap="magma")
ax[1].set(xlabel="Activos ilíquidos", ylabel="Bonos líquidos", title="Ingreso bajo, estados reservados")
fig.colorbar(im, ax=ax[1])
plt.show()
```

## Ejercicio — pruebe la política cerca de las cotas de endeudamiento

¿Se mantiene el resultado en una prueba nueva que concentra muchos hogares cerca de cada cota inferior? Genere 12,000 carteras en el rectángulo inicial. Reescale cada activo por separado para cubrir el 1% inferior de su rango. Evalúe la misma política en los tres conjuntos.

```python
x = np.random.default_rng(117).uniform([0, 0], [40, 10], (12000, 2))
for test in (x, x / [1, 100], x / [100, 1]):
    checks = dp.audit_portfolio(r.solution, test)
    print(len(checks), checks.violation.max(), checks.upper_grid.sum())
    assert checks.violation.max() <= .01
```

La peor brecha entre estas 72,000 evaluaciones ronda 0.00867. El consumo medio pasa de 0.8914 en el experimento fallido a 0.8847 en el aceptado. El último valor de `top_mass` mide la masa estacionaria en cualquiera de los dos bordes superiores, aquí cerca de 1.2 milmillonésimas. Para otra calibración inspeccione esa masa, amplíe de nuevo la malla y pruebe la sensibilidad del agregado que desea reportar. Pasar un conjunto finito de pruebas de Euler no garantiza una cota uniforme del error ni la precisión de los cálculos de bienestar.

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

## Refine donde las brechas marginales sean grandes

```python
pairs = np.stack(np.meshgrid(np.linspace(.1, 38, 19),
                             np.linspace(.05, 9.95, 17)), axis=-1).reshape(-1, 2)
r = dp.refine_portfolio(source, pairs, audit_tol=.01)
print(r.history.to_string(index=False))
print(r.solution.aggregates, r.accepted)
print(r.audit.nlargest(3, "violation").to_string(index=False))
print(r.audit[["on_grid", "tested_midpoint", "upper_grid"]].sum())
```

La prueba interna ordena los centros de las celdas por la peor violación entre los estados de ingreso. Dividir un intervalo añade una fila o columna completa. El presupuesto cuenta cada par de activos una vez por estado de ingreso. La auditoría final cubre 323 pares adicionales en cada uno de dos estados. Los indicadores de coincidencia identifican nodos finales o centros ya probados.

```python
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
h = r.history
ax[0].plot(h.cells, h.worst, "o-", label="Máximo")
ax[0].plot(h.cells, h.p95, "s-", label="p95")
ax[0].axhline(.01, color="black", ls="--")
ax[0].set(xlabel="Estados de activos e ingreso", ylabel="Violación de Euler")
ax[0].legend()
low = r.audit.query("productivity == .5")
im = ax[1].scatter(low.illiquid, low.liquid, c=low.violation, marker="s", cmap="magma")
ax[1].set(xlabel="Activos ilíquidos", ylabel="Bonos líquidos")
fig.colorbar(im, ax=ax[1])
plt.show()
```

## Ejercicio — ¿conviene reportar el consumo medio?

El algoritmo interno converge en todas las rondas. La peor brecha en los centros baja de 0.0717 a 0.0197 y luego sube a 0.0261 y 0.0269 al cambiar los puntos de prueba. ¿Qué activo explica el mayor error en la prueba final?

```python
row = r.audit.loc[r.audit.violation.idxmax()]
print(row[["next_liquid", "gap_liquid", "gap_illiquid"]])
assert row.next_liquid > 0 and row.gap_liquid > .01
```

La elección líquida es interior y su brecha ronda 0.0263. El consumo medio de 0.8914 es provisional bajo nuestro criterio de 0.01. Pruebe primero más puntos iniciales cerca de cero riqueza líquida y luego un límite superior mayor. Separe ambos experimentos para distinguir el error de interpolación del truncamiento. Repita con nuevos pares de prueba antes de comparar bienestar. La rutina cubre la familia estacionaria de dos activos descrita arriba a precios dados.

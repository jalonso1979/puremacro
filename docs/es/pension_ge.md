> 🇬🇧 [English](../pension_ge.md) · 🇪🇸 Español

# ¿Mejora el bienestar con una pensión mayor cuando cambia el salario?

[Descargar el cuaderno](tutorials/pension_ge.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una pensión mayor puede parecer atractiva si alguien más la paga. El [ejercicio de presupuesto](pension_budget.md) permite que los hogares respondan al impuesto sobre la nómina. Ahora las empresas responden al capital y al trabajo que ofrecen los hogares. Compare tres formas de financiar el mismo aumento **a partir de un solo equilibrio inicial**.

Ejecute `python -m pip install -e . matplotlib` desde la raíz de la versión en desarrollo. El ejercicio resuelve una economía teórica en una malla finita de activos. Las edades, los precios y las preferencias son ilustrativos. La distribución se propaga sin sortear historias individuales.

## 1. Agregue producción al archivo del hogar

Añada este bloque después de `lifecycle; ... end;` y antes de `solve;`. El salario, el rendimiento y el impuesto originales quedan disponibles para un ejercicio separado a precios fijos en `model.spec.model`. Al calcular el equilibrio se sustituyen los tres.

```text
pension_ge;
    alpha = 0.32;
    depreciation = 0.08;
    tfp = 1.5;
end;
```

Cada año entra una masa unitaria de hogares de 58 años sin riqueza inicial. La población es estacionaria. Sean \(K\) el capital productivo, \(L\) el trabajo en unidades de eficiencia, \(k=K/L\) y \(A\) la productividad total de los factores. Las empresas toman los precios como dados.

\[
Y=A K^\alpha L^{1-\alpha},\qquad
w=(1-\alpha)A k^\alpha,\qquad
R=1-\delta+\alpha A k^{\alpha-1}.
\]

```python
from importlib.resources import files
from pathlib import Path
import numpy as np
import puremacro as pm

path = Path(str(files("puremacro.dp").joinpath("_examples/pension_ge.mod")))
model = pm.load(path, params={"nodes": 121, "benefit": .30})
print(model.diagnose(strict=True))
base = model.steady_state(initial=(2., .23))
print(base.history.tail(3))
print(base.ratio, base.wage, base.gross_return, base.tax)
```

La búsqueda numérica varía simultáneamente \(k\) y la tasa del impuesto sobre la nómina. En cada intento se resuelven de nuevo las decisiones de ahorro, horas y jubilación. Las filas de `history` corresponden a evaluaciones de la búsqueda y carecen de interpretación temporal.

## 2. Compruebe la propiedad del capital y la factibilidad

Todo el ahorro al final del año financia capital productivo. Cuando un hogar muere, el fisco recibe la inversión completa con su rendimiento bruto. En una población estacionaria, el principal que dejan los fallecidos este año coincide con el que hereda el fisco el próximo año. Contar solo los activos de los sobrevivientes omitiría este componente. Verifique las cuentas con las medias por edad ponderadas por la probabilidad de supervivencia.

```python
p = base.household.profile()
K = p.alive @ p.saving
L = (p.alive @ p.earnings) / base.wage
np.testing.assert_allclose(K, p.alive @ (p.assets + p.exit_assets))
np.testing.assert_allclose(K / L, base.ratio)
np.testing.assert_allclose(base.estates, base.gross_return * (p.alive @ p.exit_assets))
np.testing.assert_allclose(base.tax * base.wage * L + base.estates, base.pensions)
np.testing.assert_allclose(base.output, base.consumption + model.spec.depreciation * K)
print(base.validate(strict=True))
```

El rendimiento bruto es aproximadamente 1.138. El modelo abarca únicamente las edades de 58 a 71 años. Interprete este precio dentro del ejemplo. El fisco recibe cerca de 0.898 unidades de las herencias para cubrir prestaciones de 1.495 unidades. Este supuesto incide mucho en la tasa del impuesto.

## 3. Compare el mismo aumento bajo tres esquemas de financiamiento

```python
reform = base.reform(.34, fiscal_bracket=(.10, .20), initial=(2., .23))
table = reform.summary(age=65)
print(table[["tax", "wage", "hours", "retired", "balance", "cev_percent"]].round(5))
assert table.loc["fixed", "balance"] < 0
np.testing.assert_allclose(table.loc[["baseline", "financed", "equilibrium"], "balance"],
                           0., atol=1e-9)
```

- `fixed` mantiene constantes los precios y la tasa. Una fuente externa cubre 0.324 unidades por entrante. El hogar que entra gana 1.67% en unidades de consumo equivalente.
- `financed` mantiene los precios y eleva el impuesto de 8.23% a 13.37%. El hogar pierde 3.25%.
- `equilibrium` permite el ajuste de las empresas. Al caer el capital por unidad de eficiencia, baja el salario. La tasa llega a 14.33% y la pérdida a 4.84%. La proporción de sobrevivientes jubilados a los 65 años pasa de 26.90% en la base a 58.66%.

Cada porcentaje usa la misma base. Se ajusta proporcionalmente el consumo en todos los estados de la política inicial, conservando las horas y decisiones de retiro originales, hasta igualar la utilidad de la reforma. Las últimas dos filas describen poblaciones estacionarias distintas. No miden el bienestar de quienes ya vivían al anunciarse la reforma.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3))
values = table["cev_percent"].iloc[1:]
ax.barh(values.index, values, color=np.where(values >= 0, "#007b78", "#b15134"))
ax.axvline(0, lw=1, color="black")
ax.set_xlabel("Consumo equivalente respecto a la base (%)")
fig.tight_layout()
plt.show()
```

## 4. Examine la malla y el punto inicial

Cambie `nodes` a 241 y use `initial=(2.94, .1433)` en `reform`. La pérdida del entrante con equilibrio de mercados llega a 5.16%. El punto inicial original puede llevar a un estancamiento ante un cambio discreto de política en mallas más finas. El método verifica los residuos aun cuando los precios apenas cambien. Los límites de búsqueda acotan la solución candidata sin garantizar unicidad. Un residuo pequeño en una malla no acota el error de discretización.

**Ejercicio.** Calcule por separado las horas totales y el trabajo en unidades de eficiencia. Explique por qué la salida de un trabajador de alta productividad puede cambiar el salario de equilibrio aunque apenas varíen las horas. Si el gobierno devolviera las herencias a los sobrevivientes, ¿cómo cambiarían el presupuesto público y el problema del hogar?

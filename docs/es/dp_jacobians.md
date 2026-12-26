> 🇬🇧 [English](../dp_jacobians.md) · 🇪🇸 Español

# ¿Cuándo cambia de signo el efecto de un impuesto al equilibrar los mercados?

[Descargar el cuaderno](tutorials/dp_jacobians.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Use la versión de desarrollo que incluye `economy_jacobian`. En el entorno del cuaderno, ejecute `python -m pip install -e . matplotlib` desde la raíz del repositorio.

En [la economía con redistribución](dp_economy.md), ¿qué pasa con el consumo de los hogares en el estado de baja productividad cuando sube el impuesto a la nómina? Si mantenemos fijos el salario, la tasa de interés y la transferencia, el consumo de esos hogares cae. Cuando el gobierno reparte la recaudación y el capital se ajusta, aumenta. Para aislar cada componente podemos diferenciar las ecuaciones de equilibrio.

Los cálculos son deterministas y corresponden a un modelo teórico. La distribución de hogares evoluciona mediante flujos exactos de probabilidad sobre la malla discretizada. No se extraen muestras. Las cantidades se expresan en unidades del modelo.

## 1. Compare dos estados estacionarios cercanos

La tasa inicial del impuesto es de 5%. `inputs` selecciona un nivel que se determina fuera del modelo. `parameters` identifica un parámetro de la calibración. En este último caso, PureMacro vuelve a leer las declaraciones para actualizar todas las variables que dependen del parámetro. Por ello se necesita el texto o el archivo original. Con `params` puede modificar los valores de referencia. Los demás valores que especifique explícitamente se mantienen fijos.

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from puremacro.dp.economy_jacobian import economy_jacobian

folder = Path(str(files("puremacro.dp").joinpath("_examples")))
source = folder / "redistribution.mod"
steady = economy_jacobian(
    source, inputs=["tau"], parameters=["beta"],
    outputs=["K", "C", "Y", "rebate", "low_consumption", "low_share", "next_assets"],
    verify=True,
)
print(steady.summary())
print(steady.intervention_levels)
print(steady.jacobian.round(6))

parts = pd.DataFrame({
    "direct": steady.direct["tau"],
    "feedback": steady.feedback["tau"],
    "total": steady.jacobian["tau"],
})
print(parts.round(6))
assert parts.loc["low_consumption", "direct"] < 0 < parts.loc["low_consumption", "total"]
assert steady.verified_error < 1e-5
```

La derivada del consumo total respecto a la tasa del impuesto es de aproximadamente −0.060. La derivada correspondiente a `low_consumption` es +0.061. Esa variable suma la contribución al consumo agregado de quienes se encuentran en el estado de menor productividad. Para calcular el promedio condicional, divida por su masa. La composición del grupo puede variar conforme cambia el estado de cada hogar.

## 2. Identifique los mecanismos económicos

Escriba el vector de residuos de los mercados como \(F(x,u)\), con \(x=(K,\mathrm{rebate})\) e intervenciones \(u=(\tau,\beta)\). Para una variable de interés \(g\), las ecuaciones locales son

\[
 F_x X_u=-F_u,\qquad
 \frac{dg}{du}=\underbrace{g_u}_{\mathrm{directo}}+
 \underbrace{g_x X_u}_{\mathrm{ajuste}} .
\]

Ante cada perturbación, el algoritmo vuelve a calcular las decisiones de los hogares y sus distribuciones estacionarias. El efecto directo mantiene fijas las dos incógnitas de los mercados. En ese ejercicio el presupuesto público puede quedar desequilibrado. El segundo término recoge el ajuste de ambas incógnitas. La suma satisface las identidades contables independientes con la precisión numérica indicada.

```python
A, B = steady.market_jacobian, steady.market_forcing
print(A.round(5))
print(B.round(5))
print(steady.diagnostics)
np.testing.assert_allclose(A @ steady.unknown_jacobian + B, 0, atol=1e-9)
np.testing.assert_allclose(steady.check_jacobian, 0, atol=1e-6)

d = steady.jacobian.tau
v = steady.levels
low_mean = v.low_consumption / v.low_share
slope = (d.low_consumption - low_mean * d.low_share) / v.low_share
print(round(low_mean, 6), round(slope * 0.01, 6))
```

El consumo medio en el estado de menor productividad es de aproximadamente 1.1913. Un aumento de un punto porcentual en el impuesto produce un cambio de primer orden cercano a +0.00245 unidades. Multiplicamos por 0.01 porque el modelo registra la tasa como fracción. La comparación se refiere a niveles de consumo. Para medir el bienestar use la transición completa.

## 3. Separe el anuncio de la aplicación

Ahora use los 160 periodos de la reforma declarada. La tasa pasa de 5% a 8% en la fecha 1 y a 12% en la fecha 2. Cada columna que sigue corresponde a la derivada respecto a **una sola** tasa en la fecha 0 o 4. El resto de las fechas conserva las tasas de la reforma. Los hogares conocen ambos cambios en la fecha 0. La distribución inicial y la continuación terminal permanecen fijas.

```python
import matplotlib.pyplot as plt

path = economy_jacobian(
    source, inputs=["tau"], dates=[0, 4],
    outputs=["K", "C", "Y", "rebate", "next_assets"], verify=True,
)
print(path.summary())
print(path.market_jacobian.shape, path.jacobian.shape)
consumption = path.jacobian.xs("C", level="output")
capital = path.jacobian.xs("K", level="output")
saving = path.jacobian.xs("next_assets", level="output")
print(consumption.head(7))
np.testing.assert_allclose(capital.iloc[0], 0, atol=1e-9)
np.testing.assert_allclose(capital.iloc[1:], saving.iloc[:-1], atol=1e-6)
assert path.verified_error < 1e-5

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for ax, response, ylabel in zip(axes, (consumption, capital), ("∂C/∂τ", "∂K/∂τ")):
    for date in [0, 4]:
        ax.plot(response.index[:18], response[(date, "tau")].iloc[:18],
                ".-", label=f"τ({date})")
    ax.axhline(0, color="0.5", lw=0.7)
    ax.axvline(4, color="0.6", lw=0.7, ls=":")
    ax.set(xlabel="t", ylabel=ylabel)
    ax.legend()
plt.show()
```

El capital actual se hereda. El capital de mañana coincide con el ahorro agregado de hoy. Ambas restricciones se cumplen en cada columna. Un cambio pequeño del impuesto anunciado para la fecha 4 ya afecta al consumo de la fecha 0. Su derivada es cercana a +0.00529. El anuncio cambia los incentivos para ahorrar antes de que se aplique la medida. La respuesta anticipada difiere del efecto de una medida inesperada que se diera a conocer en la fecha 4.

## 4. Evalúe la precisión de la derivada

- El algoritmo calcula derivadas parciales numéricas por diferencias centradas de los bloques económicos y resuelve el sistema lineal implícito. Los 160 periodos y las dos incógnitas producen una matriz densa de 320 por 320. Al elegir dos fechas de intervención conservamos dos columnas de respuestas. Las variables de interés se calculan en los 160 periodos.
- Para cada coordenada \(q\) el paso predeterminado es \(2\times10^{-6}\max(1,|q|)\). Cada evaluación debe cumplir la tolerancia de la ecuación de Euler y, cuando las horas son endógenas, el presupuesto y la condición de optimalidad de las horas. Esto también se exige con `strict=False`. Una perturbación puede fallar aunque el punto inicial cumpla esos requisitos.
- Lee en conjunto las columnas de `diagnostics`. `partial_gap` compara las pendientes izquierda y derecha al mover una sola coordenada. `joint_gap` mueve a la vez la intervención y las incógnitas de los mercados según su respuesta implícita. Puede detectar un quiebre que pasa inadvertido al variar las coordenadas por separado. El algoritmo limita cada cambio al paso de su coordenada y, si hace falta, repite una vez con la mitad del paso conjunto. `joint_step` indica el tamaño final de la intervención. Las filas de las incógnitas de mercado dejan vacías estas columnas conjuntas.
- Con `verify=True` el algoritmo vuelve a equilibrar los mercados en el centro y a ambos lados, con la mitad del paso original y una tolerancia de mercado de \(10^{-10}\) como máximo. `solve_gap` compara las pendientes laterales de las variables solicitadas. Esto importa porque dos pendientes opuestas pueden promediar cero. `verified_error` compara la derivada central de esas soluciones con la derivada implícita.
- `slope_gap` es la mayor brecha aplicable a cada fila. Tanto las brechas de pendientes como el error de verificación dividen cada diferencia por el máximo entre uno y los valores absolutos de ambas pendientes. Los residuos lineales y contables se miden en términos absolutos. El umbral predeterminado es 0.001. Si el sistema es singular o está muy mal condicionado, el cálculo se detiene. Usa `strict=False` para examinar las pendientes dudosas y `require()` para volver a exigir las comprobaciones.
- Un cambio en el conjunto de hogares restringidos puede generar un punto no diferenciable. Varíe `step` y la malla de activos antes de interpretar un signo sensible. Consulte [robustez numérica](dp_robustness.md). Si falla el diagnóstico, deje pendiente la conclusión local.

**Ejercicio.** Repita el cálculo estacionario con [horas endógenas](dp_labor.md) usando `labor_supply.mod`, `inputs=["tau"]` y `outputs=["L", "H", "Y", "C"]`. Omita `parameters`. Compare la respuesta de las horas totales `H` con la del trabajo efectivo `L`. ¿Por qué cambia el resultado al ponderar las horas por la productividad?

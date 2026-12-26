> 🇬🇧 [English](../dp_labor.md) · 🇪🇸 Español

# ¿Qué ocurre si los trabajadores eligen sus horas?

[Descargar el cuaderno](tutorials/dp_labor.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Ejecute `python -m pip install -e . matplotlib` desde la raíz de esta versión de desarrollo en el entorno del cuaderno.

El gobierno eleva el impuesto a la nómina de 5% a 10% y reparte la recaudación por igual. En el [capítulo 13](dp_economy.md) la oferta de trabajo es fija. Aquí los hogares pueden trabajar menos cuando cae el salario neto. ¿Se duplicará la transferencia?

## Distinga los supuestos publicados de los del ejercicio

El factor anual de descuento \(\beta=0.96\), la participación del capital \(\alpha=0.36\) y la depreciación \(\delta=0.08\) proceden de [Aiyagari (1994), sección IV, p. 675](https://doi.org/10.2307/2118417). La utilidad logarítmica es una de sus especificaciones. La elección de horas, los parámetros \(\chi=8,\nu=1\), la aproximación de la eficiencia con tres estados y la reforma fiscal son supuestos de este ejercicio. El logaritmo de la eficiencia tiene persistencia anual de 0.6 y una innovación con desviación estándar de 0.16. PureMacro integra sobre las probabilidades de Markov y actualiza directamente la masa de población. El cálculo prescinde del muestreo de hogares y de las secuencias aleatorias de choques. Las cifras describen un equilibrio teórico.

## Declare las dos decisiones

El bloque del hogar de `labor_supply.mod` incluye estas líneas.

```text
choose a(+1), hours;
net_wage=(1-tau)*w*exp(z);
transfer=rebate;
income=net_wage*hours+transfer;
c=(1+r)*a+income-a(+1);
maximize crra(c,gamma)-chi*hours^(1+nu)/(1+nu);
```

Con \(v=(1-\tau)w e^z>0\), el trabajador dispone de una unidad de tiempo y elige las horas \(h\). La condición interior y el límite de tiempo implican

\[
h=\min\!\left\{1,\left(\frac{v c^{-\gamma}}{\chi}\right)^{1/\nu}\right\}.
\]

Tanto \(\chi\) como \(\nu\) deben ser positivos. En una solución interior, la elasticidad de Frisch es \(1/\nu\) al mantener constante la utilidad marginal del consumo. Si se agota el tiempo disponible, la ganancia marginal de trabajar una hora adicional puede ser positiva. La decisión de participar en el mercado laboral o un impuesto no lineal sobre los ingresos requerirían un problema distinto.

El método de malla endógena recupera el consumo a partir de la ecuación de Euler para cada nivel candidato de ahorro. Al sustituir las horas se obtienen los activos corrientes. El algoritmo interpola el ahorro en la malla original y vuelve a resolver simultáneamente el presupuesto y la condición de horas, incluso en el límite de endeudamiento.

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/labor_supply.mod")))
model = pm.load(source)
print(model.spec.explain())
print(model.diagnose(strict=True))

x = model.solve()
print(x.validate(required=["hours", "hours_foc", "budget", "euler",
                           "market", "accounting", "tail"], strict=True))
for name, state in (("initial", x.initial.levels), ("impact", x.path.iloc[0]),
                    ("terminal", x.terminal.levels)):
    print(name, state[["tau", "H", "L", "K", "C", "rebate"]].round(6).to_dict())
print("CEV (%)", x.welfare_percent, "100 × winner_share", 100 * x.winner_share)
```

Tres ecuaciones cierran el modelo. Los activos de los hogares financian el capital \(K\). En la producción interviene el trabajo efectivo \(L=\int h e^z\,d\mu\). El gobierno fija la transferencia común en \(\tau w L\). El tiempo medio trabajado \(H=\int h\,d\mu\) difiere del trabajo efectivo. Al anunciarse la reforma, el capital se hereda del periodo anterior y las horas se ajustan de inmediato. En esta malla \(H\) cae de 0.3119 a 0.3023 al impacto y se estabiliza en torno a 0.3034. La transferencia de largo plazo pasa de 0.01946 a 0.03785. La base gravable se reduce.

## Verifique los presupuestos del hogar y del gobierno

```python
m = model.spec
chi, nu = m.labor
t = 0
s = x.path.iloc[t]
wage = (1 - s.tau) * s.w * np.exp(m.efficiency)
hours = x.hours[t]
revenue = s.tau * s.w * np.sum(x.distributions[t] * hours * np.exp(m.efficiency))
net = wage * hours + s.rebate
np.testing.assert_allclose(x.consumption[t] + x.savings[t],
                           (1 + s.r) * m.assets[:, None] + net, atol=1e-10, rtol=0)
np.testing.assert_allclose(revenue, s.rebate, atol=1e-8, rtol=0)
wedge = wage * x.consumption[t] ** (-m.gamma) - chi * hours**nu
assert np.all(np.abs(wedge[hours < 1]) < 1e-8)
assert np.all(wedge[hours == 1] >= -1e-8)
print("H", np.sum(x.distributions[t] * hours), "L", s.L)
```

Las gráficas comparan las reglas de decisión para los mismos activos y productividad antes de la reforma y al impacto. El extremo de menores activos permite observar a los trabajadores con poco margen para ajustar el ahorro.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
keep = m.assets <= 8
for j, z in enumerate(m.efficiency):
    for ax, policy in zip(axes, (x.initial.hours, x.hours[0])):
        ax.plot(m.assets[keep], policy[keep, j], label=f"z = {z:.3f}")
for ax, tax in zip(axes, (x.initial.levels.tau, x.path.tau.iloc[0])):
    ax.set(title=f"τ = {tax:.0%}", xlabel="a", ylabel="h(a, z)", ylim=(0, 0.6))
    ax.legend()
plt.show()
```

## Interprete el bienestar

El equivalente en consumo modifica de forma permanente el consumo de referencia **manteniendo fijas las horas de referencia**. El valor de la reforma incorpora el costo de trabajar las horas elegidas bajo la nueva política. Cuando la aversión relativa al riesgo difiere de uno, use el componente de consumo `initial.consumption_value` para invertir la variación de consumo. El valor total `initial.value` incluye también el costo de las horas. El resultado expresa el cambio equivalente en consumo en términos porcentuales.

El equivalente ex ante ronda −0.1365% en esta malla. Al repetir con `params={"nodes": 480, "T": 240}` en `pm.load` se obtiene −0.1367%. La proporción de ganadores pasa de 14.2% a 13.9%. Esta comparación altera dos decisiones numéricas. Use [comparaciones que mantienen fijo lo demás](dp_robustness.md) para aislar sus efectos.

**Ejercicio.** Fije `gamma=2` y `nu=2` conjuntamente mediante `params`. ¿Cómo reaccionan las horas y el bienestar? Varíe después un solo parámetro para distinguir la aversión al riesgo de la elasticidad laboral. Para comparar tipos permanentes consulte [las medidas de bienestar por tipo](dp_household_types.md).

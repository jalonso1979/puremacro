> 🇬🇧 [English](../pension_transition.md) · 🇪🇸 Español

# ¿Quién gana si la reforma de las pensiones entra en vigor hoy?

[Descargar el cuaderno](tutorials/pension_transition.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

La [comparación estacionaria](pension_ge.md) supone que cada generación vive toda su vida bajo una misma regla. A una persona que hoy tiene 71 años le queda un pago. Ya ahorró y ya eligió cuándo pensionarse. ¿Cuánto gana si aumenta la pensión? ¿Quién paga el aumento?

Instale el paquete de desarrollo o ejecute `python -m pip install -e . matplotlib` en el repositorio. Siga el orden de las celdas. Es una economía teórica. Se propagan exactamente las probabilidades sobre la malla de activos. No se sortean historias individuales ni se estiman los efectos de una reforma observada.

## 1. Anuncie un cambio permanente

El archivo agrega este bloque después de `solve;` en el modelo estacionario. Los hogares conocen la reforma antes de decidir en la fecha cero. La pensión base era de 0.30 unidades del bien por año. El incremento es inmediato para todos los pensionados. Cada uno conserva el multiplicador de la edad a la que solicitó la pensión.

```text
transition;
    pension = new_base;
    periods = 28;
    start = 0;
    protect = false;
end;
```

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

file = files("puremacro.dp").joinpath("_examples/pension_path.mod")
model = pm.load(file, params={"new_base": 0.34})
reform = model.solve()
old, new = reform.initial, reform.terminal
path = reform.path
print(reform.validate(strict=True, required=["government", "ownership", "goods", "terminal"]).passed)
print(path.loc[[0, 1, 2, 27], ["capital", "labor", "tax", "estates", "pensions"]].round(5))
print(len(reform.residual_history), reform.residual_history[-1], reform.tail_error)
```

`model.steady_state()` devuelve el equilibrio original. A partir de ese equilibrio la llamada equivalente es `old.transition(.34, periods=28)`. Para elegir el equilibrio final páselo con `terminal=`. Sólo pueden cambiar la pensión base y los precios de equilibrio, incluida la tasa del impuesto.

## 2. Reconstruya el presupuesto del primer año

Cada año entra una masa unitaria de hogares a los 58 años sin activos. Al inicio se hereda la distribución anterior condicionada a la edad. Cada estado registra riqueza y productividad del trabajador o la edad a la que solicitó su pensión. El capital inicial \(K_t\) incluye el principal \(D_t\) de quienes fallecieron después de ahorrar. El gobierno recibe su valor con el rendimiento bruto **del periodo actual**, incluso en la fecha del anuncio.

\[
K_{t+1}=S_t,\quad D_{t+1}=\sum_j (1-s_j)S_{tj},\qquad
\tau_t w_t L_t + R_t D_t = B_t.
\]

\(S_{tj}\) es el ahorro total a la edad \(j\), ponderado por la masa que llegó viva a esa edad. \(s_j\) es la probabilidad de sobrevivir un año más y \(B_t\) el gasto en pensiones. El salario y el rendimiento responden a \(K_t/L_t\). Aunque el capital esté predeterminado, hoy mismo puede cambiar la oferta de trabajo. Verifique por separado la restricción de recursos.

```python
np.testing.assert_allclose(reform.distribution[0], old.household.distribution)
np.testing.assert_allclose(path.capital, path.owners + path.estate_principal)
np.testing.assert_allclose(path.capital.iloc[1:], path.saving.iloc[:-1])
assert abs(path.estates.iloc[0] - path.gross_return.iloc[0]*old.estates/old.gross_return) < 1e-10
goods = path.output + (1-old.economy.depreciation)*path.capital - path.consumption - path.saving
print(abs(goods).max(), abs(path.balance).max())
print(reform.by_age.loc[0, ["inherited_claims", "claims", "retired"]].round(4))
print(100*np.array([old.tax, path.tax.iloc[0], new.tax]))
```

El impuesto sobre la nómina pasa de 8.23 % a 13.38 % en el primer año y llega a 14.33 % en el equilibrio final. Para cada edad en `by_age`, la fracción pensionada es la suma de quienes ya cobraban y quienes solicitan la pensión hoy. La tabla `path` pondera esas fracciones por la supervivencia. La columna `claims` mide solicitudes por unidad de nuevos hogares y puede exceder uno.

## 3. Compare el bienestar durante los años que faltan

El año de entrada es cero para quienes hoy cumplen 58 años y −13 para quienes cumplen 71. Un equivalente positivo indica cuánto habría que aumentar el consumo bajo la regla anterior para igualar el bienestar con la reforma. Se ajusta proporcionalmente el consumo restante, se mantienen las horas del plan original y se promedia la utilidad sobre estados heredados, productividad futura y supervivencia. Quienes sobreviven al año 27 conservan su propia riqueza y sus derechos al aplicar las políticas del equilibrio final.

```python
gain = reform.cohorts.cev_percent
print(gain.loc[[-13, -4, -3, 0, 1, 27]].round(4))
print(100*old.household.consumption_equivalent(new.household))
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
left.plot(path.index, 100*path.tax, color="#0d7168")
left.axhline(100*old.tax, ls="--", color="0.45")
left.set(xlabel="t", ylabel="τ (%)")
right.bar(gain.index, gain, color=np.where(gain >= 0, "#0d7168", "#b45431"))
right.axhline(0, color="0.3", lw=0.8)
right.set(xlabel="t₀", ylabel="CEV (%)")
plt.show()
```

En esta malla, la ganancia a los 71 años es de 6.46 %. El signo cambia entre los 61 y los 62 años. Quien entra hoy pierde 2.97 %. Quien entra en el equilibrio final pierde 4.84 %. Comparar sólo los dos estados estacionarios deja fuera las ganancias de los pensionados actuales.

## 4. ¿Cambian las solicitudes antes del primer pago nuevo?

Estudie por separado una reducción a 0.299 anunciada hoy y vigente desde la fecha 2. Con `protect=True`, quien solicita la pensión en la fecha 1 conserva la base anterior de por vida. Quien la solicita en la fecha 2 recibe la base nueva. Con `protect=False`, todos pasan a la nueva base en la fecha 2. Ambas reglas respetan el multiplicador de la edad de solicitud.

```python
later = old.transition(.299, periods=28, start=2, protect=True)
print(later.path.loc[:3, ["claims", "inherited_claims", "pensions", "tax"]].round(6))
print(later.cohorts.loc[[0, 1, 2], "cev_percent"].round(5))
```

Las solicitudes suben a 0.878 por entrante un año antes de la implementación y luego bajan a 0.766. Compare esos flujos con 0.823 en el equilibrio original. La reducción anunciada y el aumento inmediato difieren en magnitud, signo y fecha. La diferencia entre ambos ejercicios no identifica por sí sola el efecto de proteger derechos adquiridos.

## 5. Evalúe la precisión de la trayectoria

El algoritmo resuelve hacia atrás la vida de cada cohorte a precios tentativos, propaga las probabilidades hacia adelante y actualiza el capital por unidad de trabajo efectivo y el impuesto. Debe transcurrir al menos una vida completa desde la implementación para que se extingan los derechos protegidos. Se verifican los errores de equilibrio ajustados por escala. Al inicio del periodo `periods` se revisan el capital, el principal de las herencias y la máxima distancia de variación total entre distribuciones por edad. Alargue el horizonte para evaluar la sensibilidad a los precios terminales impuestos.

Para el aumento inmediato, los horizontes de 28 y 42 años dan el mismo impacto a seis decimales. **Falta comprobar la robustez a la malla con ahorro discreto.** El [ejercicio W](pension_refinement.md) repite el experimento con ahorro continuo y horizontes más largos. Con 81 nodos apareció un ciclo y con 161 nodos no se logró vaciar los mercados. Las decisiones discretas de ahorro y retiro pueden saltar de un lado al otro del equilibrio. Una búsqueda fallida no demuestra que el equilibrio no exista. Examine otras mallas, valores de `damping` y equilibrios estacionarios antes de interpretar las magnitudes. Aumentar sólo `max_iter` no resuelve un ciclo.

A continuación, [estime un modelo de hogares con datos de Estados Unidos](ha_estimation.md) y evalúe una predicción distributiva excluida del objetivo.

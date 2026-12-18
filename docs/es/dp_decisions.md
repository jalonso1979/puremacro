> 🇬🇧 [English](../dp_decisions.md) · 🇪🇸 Español

# Equilibrios de búsqueda y decisiones de jubilación

## ¿Cuántas tasas impositivas financian la misma prestación?

En `search.mod` los ocupados ganan una unidad menos un impuesto. Los desempleados reciben una prestación de 0.60 y eligen la intensidad de la búsqueda. El esfuerzo cuesta 0.30 y eleva de 0.20 a 0.70 la probabilidad de encontrar trabajo el próximo periodo. Cada periodo se pierde el 10% de los empleos. Los ocupados de hoy financian las prestaciones de hoy.

Las últimas líneas del [archivo de programación dinámica](dp_modfiles.md) describen la incertidumbre y el presupuesto público. Los trabajadores eligen el esfuerzo antes de conocer su situación laboral futura.

```text
transitions;
  job(+1) ~ bernoulli(job*(1-sep) + (1-job)*(.2+.5*effort));
end;
aggregates; L = job; Search = effort; end;
clear = tax*L - b*(1-L);
solve(method=policy_iteration, equilibria=enumerate, ties=mix);
```

Ejecute los bloques en orden con los ejemplos instalados.

```python
from importlib.resources import files
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("search.mod").read_text()
result = dp.solve_mod(source, params={"b": .60})
assert len(result.equilibria) == 3
for eq in result.equilibria:
    print(eq.price, eq.distribution[0], eq.action_probabilities[0][1])
    assert abs(eq.clearing_residual) < 1e-12
    assert eq.bellman_residual < 1e-12
assert len(dp.solve_mod(source, ties="pure").equilibria) == 2
```

| Impuesto | Desempleo | Probabilidad de búsqueda intensa entre los desempleados |
|---:|---:|---:|
| 0.085714 | 12.50% | 100% |
| 0.188421 | 23.90% | 23.69% |
| 0.300000 | 33.33% | 0% |

La búsqueda intensa aumenta el empleo, reparte el costo de las prestaciones entre más trabajadores y mantiene alto el rendimiento de conseguir un empleo. En el equilibrio con impuestos altos ocurre lo contrario. Con la tasa intermedia, los trabajadores son indiferentes. El presupuesto público determina cuántos desempleados buscan con intensidad. El algoritmo combina **masas estacionarias por estado y acción** y divide por la masa de cada estado para recuperar las probabilidades condicionales. El agregado `Search` mide la búsqueda intensa en la población total.

`dp.enumerate_equilibria(dp.load_mod(source), ties="mix")` da el mismo resultado. Verifica la optimalidad de cada acción que recibe masa, la estacionariedad y el residuo presupuestario. Solo considera el intervalo de precios indicado. Una tupla vacía indica que no hay un equilibrio admisible en ese intervalo. `ties="pure"` excluye las mezclas interiores.

**Alcance.** La enumeración exige un estado binario, dos acciones, un precio y ningún choque adicional. Solo uno de los estados admite ambas acciones. Cada política pura debe inducir una cadena irreducible. El pago puede depender de forma afín del precio. La factibilidad, las probabilidades y las definiciones de los agregados deben ser independientes del precio. El residuo de equilibrio debe ser afín en el precio dados los agregados, y afín en los agregados dado el precio. Esto permite `tax*L`. El algoritmo rechaza formas incompatibles y mezclas sin identificar.

Para fijar el impuesto, declare un parámetro en lugar del precio y quite la condición de equilibrio y la enumeración. En Python se puede usar `model.bernoulli("job", expression)`. La iteración de valor y la de política estacionarias con NumPy admiten además choques exógenos de Markov independientes del sorteo laboral dados el estado y la acción actuales. La agregación promedia los sucesores posibles. La simulación genera trayectorias realizadas.

## ¿Cuándo cambia la jubilación al refinar la malla de activos?

```python
retirement = examples.joinpath("retirement.mod").read_text()
report = dp.refine_decision(
    retirement, state="assets", event="retire",
    nodes=[17, 33, 65, 129, 257], params={"pension": 1.068},
)
print(report[["nodes", "initial_value", "mean_period_given_event", "changed_share"]])
assert report.mean_period_given_event.tolist() == [4, 4, 3, 3, 3]
assert report.changed_share.tolist()[1:] == [0., 1., 0., 0.]
```

Con una pensión de 1.068 la cohorte se jubila un periodo antes al pasar de 33 a 65 puntos. Un pequeño cambio en el valor puede hacer que toda la cohorte cruce el umbral de decisión. El ejercicio mide la sensibilidad a la malla y mantiene fijo el modelo económico.

El primer tamaño debe coincidir con la malla declarada. Cada malla posterior subdivide cada intervalo anterior en partes iguales. Use VFI de horizonte finito con NumPy, precios fijos y sin matriz terminal. Si hay varias distribuciones estacionarias de los choques, indique `newborns` explícitamente.

La expresión binaria `event` usa `age` desde cero. La tabla cuenta la primera ocurrencia en **periodos desde uno**. `first_event_mass` incorpora la supervivencia y `no_event_probability` incluye la muerte antes del evento. `changed_share` compara mallas sucesivas para los mismos hogares, con condiciones iniciales, choques y supervivencia idénticos. Detecta cambios que se compensan aunque dos mallas produzcan tasas agregadas iguales.

Para otro ejercicio sobre el costo fiscal de proteger a quienes ya se jubilaron, consulte [¿Quién paga por proteger a los jubilados actuales?](pension_reform.md).

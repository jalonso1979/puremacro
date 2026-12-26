> 🇬🇧 [English](../pension_budget.md) · 🇪🇸 Español

# ¿Quién paga el aumento de la pensión?

[Descargar el cuaderno](tutorials/pension_budget.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

En el [ejercicio de jubilación](lifecycle.md), subir la pensión base anual de 0.30 a 0.34 aumentó el bienestar privado alrededor de 3.88% en unidades de consumo. La tasa de cotización se mantuvo en 12% y una fuente externa cubrió el déficit. ¿Qué pasa cuando cada plan tiene que equilibrar su propio presupuesto?

Use el mismo modelo teórico. Cada año entra una cohorte de masa unitaria a los 58 años. Mantenga fijos el salario y el rendimiento bruto. Siga directamente la distribución del ahorro, la productividad y las decisiones de retiro, sin generar historias individuales.

Ejecute `python -m pip install -e . matplotlib` desde la raíz de esta versión de desarrollo.

## 1. Contabilizar las herencias

Cada perfil por edad está condicionado a la supervivencia. Multiplique por la probabilidad \(\ell_t\) de alcanzar la edad \(t\) para obtener totales anuales por persona que entra. Denote por \(y_t\) el ingreso laboral bruto medio, por \(B_t\) la pensión media pagada con los multiplicadores de retiro, por \(S_t\) el ahorro medio al final del periodo y por \(s_t\) la probabilidad de llegar a la siguiente edad.

El gobierno recibe todo el ahorro que dejan los fallecidos, con su rendimiento bruto \(R\) el año siguiente. En una población estacionaria, las herencias del año anterior tienen el mismo tamaño que las de este año. Con riqueza inicial nula, el superávit del gobierno es

\[
G = \sum_t \ell_t \left[\tau_t y_t + R(1-s_t)S_t - B_t\right].
\]

```python
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
import numpy as np
from puremacro.dp import balance_pension, load_lifecycle, pension_accounts

path = Path(str(files("puremacro.dp").joinpath("_examples/lifecycle_claim.mod")))
def plan(benefit, nodes=121):
    return load_lifecycle(path, params={"benefit": benefit, "nodes": nodes})

original = plan(.30)
household = original.solve()
p = household.profile()
a = pension_accounts(household)
print(a.round(5))
np.testing.assert_allclose(a.balance, p.alive @ p.balance + a.estates)
np.testing.assert_allclose(a.estates, 1.025 * (a.saving - a.assets))
```

Las cotizaciones por sí solas dejan un déficit de 0.8773 unidades del bien por persona que entra. El ingreso por herencias de 0.1744 lo reduce a 0.7029. Sumar el principal de las herencias al ingreso bruto duplicaría el principal. La segunda comprobación lo recupera de forma independiente a partir de la diferencia entre la inversión agregada y los activos en manos de los supervivientes.

## 2. Financiar ambos planes

`balance_pension` sustituye el perfil por edad del instrumento seleccionado por una tasa o un monto uniforme. En cada intento los hogares vuelven a elegir ahorro, horas y fecha de jubilación. El intervalo indica dónde buscar. Conserve el modelo original para las comparaciones.

```python
base = balance_pension(original, bracket=(.24, .30))
reform = plan(.34)
low = balance_pension(reform, bracket=(.36, .38))
middle = balance_pension(reform, bracket=(.44, .46))
high = balance_pension(reform, bracket=(.50, .51))
for result in (base, low, middle, high):
    h = result.household
    cev = 100 * base.household.consumption_equivalent(h)
    print(f"{result.value:.3%}", round(h.profile().retired.loc[65], 4),
          round(result.accounts.hours, 4), round(cev, 3), result.residual)
    assert result.validate(required=["fiscal", "relative_fiscal", "estate_flow"]).passed
print(low.history.round(8))
```

| Pensión base | Tasa de cotización | Jubilados entre los supervivientes a los 65 | Años de trabajo a tiempo completo por persona que entra | Consumo equivalente |
|---|---:|---:|---:|---:|
| 0.30 | 27.16% | 57.07% | 5.705 | 0.00% |
| 0.34 | 36.80% | 65.94% | 5.338 | −4.84% |
| 0.34 | 44.62% | 92.43% | 4.812 | −12.02% |
| 0.34 | 50.01% | 100.00% | 4.471 | −16.93% |

Con 121 nodos de activos, **al menos tres tasas de cotización** financian la pensión más alta. Al subir la tasa, algunos trabajadores se jubilan antes. Disminuye la base gravable y aumenta el número de beneficiarios. Los ingresos necesarios pueden cambiar de golpe.

El plan de referencia ahora se equilibra con una tasa de 27.16%. Para la solución de 36.80%, reducir el consumo del plan de referencia en 4.84% en todos los estados, sin cambiar las horas, igualaría la utilidad esperada al entrar bajo la reforma. Las tres comparaciones corresponden a cohortes estacionarias con precios fijos. Queda por estudiar la transición para los hogares ya vivos y la selección de un equilibrio.

## 3. Detectar saltos de un lado a otro del cero

```python
import matplotlib.pyplot as plt

rates = np.linspace(.34, .54, 51)
def surplus(rate):
    return pension_accounts(replace(reform, tax=rate).solve()).balance
gaps = np.array([surplus(rate) for rate in rates])
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
ax.axhline(0, color="0.5", lw=1)
ax.scatter(100*rates, gaps, s=13, label="Saldos calculados")
ax.scatter([100*r.value for r in (low, middle, high)], [0]*3,
           marker="D", color="tab:orange", label="Soluciones verificadas")
ax.set(xlabel="Tasa de cotización (%)", ylabel="Superávit por persona que entra")
ax.legend()
plt.show()

assert surplus(.38) > 0 > surplus(.40)
try:
    balance_pension(reform, bracket=(.38, .40))
except ValueError as error:
    assert "unbalanced candidate" in str(error)
    print(error)
else:
    raise AssertionError("Se esperaba un salto con esta malla")
```

El saldo cambia de signo entre 38% y 40%. Cerca de 39.71% cambia una decisión discreta y la tasa propuesta deja un desequilibrio. El algoritmo verifica que tanto el valor absoluto del superávit como su cociente en valor absoluto respecto al gasto en pensiones sean menores o iguales a `tol`, cuyo valor predeterminado es \(10^{-9}\). Un intervalo de búsqueda estrecho por sí solo no garantiza una raíz. Por eso la gráfica deja los puntos separados.

## 4. Cambiar de instrumento y de malla

```python
fixed_tax = balance_pension(plan(.30, 61), instrument="pension", bracket=(.12, .25))
print(fixed_tax.value, fixed_tax.accounts.balance)
for nodes in (61, 121, 241):
    old = balance_pension(plan(.30, nodes), bracket=(.24, .30))
    new = balance_pension(plan(.34, nodes), bracket=(.36, .38))
    print(nodes, old.value, new.value,
          100 * old.household.consumption_equivalent(new.household))
```

Al mantener la tasa de cotización en 12% y conservar los multiplicadores de jubilación, la malla de 61 nodos da una pensión base de 0.20762. Con 121 nodos, el mismo intervalo de pensiones conduce a un salto y se rechaza la solución propuesta. En el intervalo de tasas más bajas, pasar de 121 a 241 nodos cambia la tasa que financia la reforma de 36.80% a 37.09% y el consumo equivalente de −4.84% a −5.09%.

**Ejercicio.** Pruebe el intervalo de 50% a 51% con 241 nodos. Los saldos en ambos extremos son positivos. Explique por qué esto impide aplicar ahí la búsqueda por cambio de signo y por qué aún podrían existir soluciones dentro del intervalo. ¿Qué aspectos de la fórmula de pensión y de la malla de activos cambiaría antes de usar el modelo para estudiar una política pública?

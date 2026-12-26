> 🇬🇧 [English](../household_panel.md) · 🇪🇸 Español

# ¿Cómo usaron sus tarjetas las mismas familias en 2007 y 2009?

[Descargar el cuaderno](tutorials/household_panel.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

El [ejercicio sobre liquidez](household_liquidity.md) ordena familias de distintos cortes transversales. El [panel de la Reserva Federal de 2007 y 2009](https://www.federalreserve.gov/econres/scf_2009p.htm) sigue a las familias en dos entrevistas. Clasifíquelas una sola vez por su saldo en cuenta corriente en 2007. ¿Qué parte del cambio de los cargos nuevos de cada grupo corresponde a familias con cargos positivos en ambas fechas?

Ejecute `python -m pip install -e .` desde la raíz de la versión de desarrollo. El capítulo usa cuadros agregados incluidos en el paquete y funciona sin conexión.

## 1. Determine el denominador

```python
import numpy as np
from puremacro.models.household_panel import card_panel, card_transitions

panel = card_panel()
source = panel.attrs["sources"]
for stage in source["stages"]:
    print(stage["stage"], stage["retained"], round(stage["weight_share"], 4))
assert source["public_families"] == 3857
assert panel.loc["all", "families"] == 1895
print(panel[["families", "weight_share", "card_2007", "card_2009"]].round(3))
```

El archivo público contiene 19,285 registros, cinco versiones de cada familia. El filtro conserva 1,895 familias que representan el 54.55% del peso del panel. Los dos grupos se reparten el peso retenido. El primero incluye a quienes carecían de cuenta corriente o tenían menos de 1,000 dólares en ella. El segundo reúne saldos de 1,000 dólares en adelante. Este umbral ilustrativo se expresa en dólares nominales. Quedan fuera de la medida otros ahorros y la capacidad de endeudamiento.

El [diccionario del panel](https://www.federalreserve.gov/econres/files/codebk2009p.txt) distingue las variables iniciales con X y las de seguimiento con P. Exigimos valores estables entre los cinco registros y códigos de respuesta J y K iguales a cero en las preguntas de tenencia, cantidad, monto y gasto. Admitimos los saltos documentados de quienes carecen de cuenta o tarjeta. Un monto declarado de −1 significa cero. La [correspondencia de 2007](https://www.federalreserve.gov/econres/files/createpanel.zip) agrupa partidas para el saldo en cuenta corriente (`X091001`) y los cargos nuevos (`X09205`). En 2009 se pregunta directamente el total de cargos nuevos (`P09205`). Algunos agregados de 2007 incluyen datos editados o reubicados. El tratamiento de confidencialidad puede ocultar cambios incluso si coinciden códigos y valores.

## 2. Compare cambios en las mismas familias

Sea \(C_{it}\) el importe de los cargos nuevos de la familia \(i\) en sus últimos estados de cuenta en el año de entrevista \(t\). Para un grupo fijo de saldos \(g\), calcule el cambio medio dentro de cada versión \(m\) con sus ponderadores de panel \(w_{im}\). Cada familia contribuye una vez por versión.

\[
\widehat{\Delta}_g =
\frac{1}{5}\sum_{m=1}^{5}
\frac{\sum_{i\in g}w_{im}\,(C_{i,2009}-C_{i,2007})}
     {\sum_{i\in g}w_{im}} .
\]

```python
print(panel[["charges_2007", "charges_2009", "change", "change_se"]].round(2))
np.testing.assert_allclose(panel.charges_2009 - panel.charges_2007, panel.change)
gap = panel.attrs["contrast"]
print(gap["order"], gap["change"], gap["se"])
print(panel[["exceeds_income_2007", "exceeds_income_2009"]].round(3))
```

Los cargos nuevos en los últimos estados de cuenta de tarjetas de crédito y de servicio aumentaron 34.02 dólares por familia en el grupo de menor saldo y disminuyeron 107.47 dólares en el de mayor saldo. Los montos son nominales. La diferencia de cambios fue de 141.48 dólares con un error estándar aproximado de 47.25 dólares. Se incluyen las familias sin tarjeta. Al inicio, el 37.39% del primer grupo y el 84.27% del segundo tenían tarjeta. Las compras en efectivo o con tarjeta de débito quedan fuera. Otra pregunta (`X7510` y `P7510`) indaga si el gasto anual excedió el ingreso. El pago neto de deudas cuenta como gasto inferior al ingreso.

## 3. Descomponga el cambio y distinga entre tenencia y uso

```python
flows = card_transitions()
for group, row in panel.iterrows():
    cells = flows.loc[group]
    joint = cells.share.unstack()
    conditional = joint.div(joint.sum(axis=1), axis=0)
    np.testing.assert_allclose(conditional.sum(axis=1), 1)
    np.testing.assert_allclose(cells.contribution.sum(), row.change, atol=1e-8)
    both = ("positive", "positive")
    print(group, joint.loc[both], conditional.loc[both], cells.loc[both, "contribution"])
```

En el grupo de mayor saldo, el 52.83% del peso corresponde a familias con cargos positivos en las dos fechas. De quienes declararon cargos positivos inicialmente, cerca del 79.5% volvió a hacerlo. La primera proporción es conjunta y la segunda condiciona en el estado de 2007. Las familias con cargos positivos en ambas fechas aportaron −70.07 dólares al cambio medio del grupo de mayor saldo. Cada contribución emplea el denominador del grupo entero. `zero_charges` incluye titulares que no recibieron un estado de cuenta el mes anterior. `no_card` indica que la familia carece de tarjeta.

**Ejercicio.** Sume las contribuciones de las familias que empezaron a registrar cargos positivos y de las que dejaron de registrarlos. ¿Qué margen pesa más en cada grupo? Explique por qué la diferencia entre grupos no identifica una propensión marginal a consumir. La composición familiar puede variar. Los dos estados de cuenta no cubren los dos años entre entrevistas ni permiten fechar las compras con respecto a una sorpresa monetaria.

## Reproduzca las estimaciones

Para cada media, promedie las cinco razones calculadas con los pesos `P42001` correspondientes. Para la brecha, reste los grupos dentro de cada cálculo de ponderación. Según la [convención de la SCF para errores muestrales](https://www.federalreserve.gov/econres/files/codebk2007.txt), sume la varianza muestral de las 999 estimaciones con pesos de réplica publicados y 6/5 de la varianza de las cinco estimaciones por versión. Vincule `WT1B` y `MM` por sufijo numérico y multiplique el peso por su multiplicidad. El procedimiento no genera nuevas muestras. Incorpora la variabilidad de los pesos dentro de la selección. Persisten los problemas de selección y de cambios en las preguntas.

Descargue los cinco archivos indicados en `source["urls"]` en una carpeta. Desde la raíz del repositorio ejecute

```bash
python tools/reference_validation/household_panel.py --raw /path/to/panel
```

El verificador coteja las huellas de los archivos, vincula las familias, aplica los filtros y reproduce ambos cuadros agregados sin guardar registros familiares.

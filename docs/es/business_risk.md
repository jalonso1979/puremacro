> 🇬🇧 [English](../business_risk.md) · 🇪🇸 Español

# ¿Cuánta concentración de la riqueza explican la paciencia y el riesgo empresarial?

[Descargar el cuaderno](tutorials/business_risk.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

En el [ejercicio V](ha_estimation.md), una economía con un activo se aproximó a la razón capital/producto de Estados Unidos, pero asignó al 1% más rico de las familias apenas 3.77% de la riqueza. La participación observada fue de 35.10%. Ahora permitimos que los hogares difieran en cuánto valoran el consumo futuro y en el riesgo que enfrentan al invertir sus ahorros. Reservamos la participación del 1% más rico para evaluar el modelo por separado.

Instale el paquete de desarrollo o ejecute `python -m pip install -e . matplotlib` desde la raíz del repositorio. Ejecute las celdas en orden. El modelo calcula directamente la distribución invariante. Todos los momentos empíricos provienen de datos observados de Estados Unidos.

## 1. Mida la proporción de familias propietarias

La [Survey of Consumer Finances de 2022](https://www.federalreserve.gov/econres/scfindex.htm) registra el patrimonio neto de las familias y el valor de sus participaciones en empresas privadas. En el caso inicial, una familia se clasifica como propietaria si el valor neto de esas participaciones es positivo. Considere dos criterios alternativos. El primero usa la declaración de propiedad de la familia. El segundo exige una participación de valor neto positivo en empresas que la familia administra activamente. Revise las definiciones antes de comparar las cifras.

```python
from dataclasses import replace
from importlib.resources import files

import matplotlib.pyplot as plt
import pandas as pd
import puremacro as pm
from puremacro.models.business_targets import business_targets
from puremacro.models.wealth_targets import wealth_targets

w = wealth_targets()
b = business_targets()
labels = ["owner_share", "owner_wealth_share", "owner_fraction_top1"]
definitions = {d: business_targets(definition=d) for d in ("positive", "hbus", "active")}
print(100*pd.DataFrame(definitions).loc[labels].round(5))
print(pd.Series(b.attrs["standard_errors"])[labels])
print(b["owner_nonbusiness_share"], b["business_to_wealth"])
```

Las familias propietarias representan 12.81% del total y poseen 51.13% del patrimonio neto. Reste del patrimonio de cada familia el valor neto de sus participaciones empresariales y conserve la clasificación original. Las propietarias aún poseen 37.24% del patrimonio restante. Este ejercicio contable no explica por qué difieren los dos grupos.

El archivo público contiene 4,595 familias con cinco imputaciones oficiales por familia. Para medir la incertidumbre de la encuesta se combinan 999 juegos de ponderaciones de réplica con la variación entre imputaciones. Por ejemplo, el error estándar de la participación de las familias propietarias en la riqueza es de 1.48 puntos porcentuales. En `b.attrs` encontrará las fuentes, las definiciones y la matriz de covarianza. Para reproducir los cálculos con los archivos oficiales, consulte `tools/reference_validation/business_targets.py`. La [Penn World Table 11.0](https://doi.org/10.34894/FABVLR) aporta la razón capital/producto, la participación del capital en la producción y la depreciación de Estados Unidos para el mismo año.

## 2. Declare tipos permanentes de hogares

El archivo añade el siguiente bloque después de `equilibrium; ... end;`. El escalar `fraction` asigna a los dos tipos de hogares la misma probabilidad de poseer una empresa. Un vector de dos elementos permite que esa probabilidad difiera según el grado de paciencia. La primera ponderación corresponde al primer factor de descuento. El vector `betas` fija los factores de descuento que rigen las preferencias en este bloque.

```text
risk_types;
    betas = [beta, patient];
    weights = [1-weight, weight];
    owner_share = fraction;
    return_sd = risk;
    high_prob = probability;
end;
```

El rendimiento bruto de una familia propietaria es \(R=1+r+\epsilon\). El rendimiento adicional es independiente de los choques pasados y del ingreso laboral. Con probabilidad \(p\) vale \(s\sqrt{(1-p)/p}\). En los demás casos vale \(-s\sqrt{p/(1-p)}\). Su media es cero y su desviación estándar es \(s\). Las familias sin empresa reciben \(1+r\). Cada grupo elige cuánto ahorrar antes de conocer el rendimiento del siguiente periodo. En una solución interior se cumple

\[
c_t^{-\gamma}=\beta_i E_t[R_{t+1}c_{t+1}^{-\gamma}].
\]

El rendimiento entra en la esperanza porque determina los recursos del periodo siguiente. Cada hogar tiene un activo. Los propietarios exponen todo su saldo al riesgo empresarial. El modelo no permite elegir si se emprende un negocio ni diversificar la cartera. El acervo de activos sirve como aproximación al patrimonio neto familiar. Los patrimonios negativos que registra la encuesta quedan fuera del modelo.

```python
source = files("puremacro.dp").joinpath("_examples/business_risk.mod")
fixed = dict(alpha=w.attrs["alpha"], delta=w.attrs["delta"], fraction=b.owner_share,
             beta=.82, patient=.92, weight=.10, risk=.04, nodes=600, amax=5000)
model = pm.load(source, params=fixed)
print(model.diagnose(strict=True).passed)
print(model.spec.explain())
```

## 3. Infiera la composición de la población

Fije los dos factores de descuento, el proceso del ingreso laboral y la distribución del riesgo. La razón observada \(K/Y\) determina \(r=\alpha/(K/Y)-\delta\). A esos precios resuelva los cuatro problemas de los hogares. Calcule por separado para las familias propietarias y las que no lo son qué proporción de hogares pacientes reproduce la riqueza media de cada grupo. Si alguna media queda fuera del intervalo entre las dos medias condicionales disponibles, el procedimiento falla. Por último, vuelva a calcular los precios de equilibrio y verifique los tres momentos objetivo.

```python
match = model.spec.match_shares(capital_output=w.capital_output, owner_share=b.owner_share,
                                owner_wealth_share=b.owner_wealth_share)
report = match.validate(strict=True, required=["matching", "capital", "goods", "euler"])
print(report.metadata["targets"])
print(match.groups[["beta", "owner", "weight", "capital", "wealth_share", "upper_mass"]])
print(match.economy.weights, match.economy.owner_share)
```

Los hogares más pacientes representan 10.05% del total. La proporción estimada de propietarios es de 8.08% entre los hogares menos pacientes y de 55.12% entre los más pacientes. Estas proporciones dependen de los supuestos sobre preferencias y riesgo. La encuesta no observa los factores de descuento. Al elevar de 0.82 a 0.84 el factor de descuento de los hogares menos pacientes y volver a ajustar la composición, el Gini llega a 0.831, pero el 1% más rico sigue concentrando apenas 22.45% de la riqueza.

## 4. Compare las predicciones con los datos

Conserve las ponderaciones estimadas de los grupos y reduzca a cero el riesgo empresarial. Después restablezca el riesgo y asigne a ambos tipos de hogares la misma probabilidad de ser propietarios, sin alterar la proporción total de propietarios. En ambos ejercicios deje que los precios se ajusten. No vuelva a estimar las ponderaciones de los grupos para recuperar el ajuste original.

```python
e = match.economy
safe = replace(e, return_sd=0.).solve()
independent = replace(e, owner_share=b.owner_share).solve()
observed = pd.concat([w, b.drop(["owner_nonbusiness_share", "business_to_wealth"])])
table = pd.DataFrame({"US": observed, "A": match.moments, "B": safe.moments,
                      "C": independent.moments})
print(table.round(4))
fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
(100*table.loc[["top1_share", "owner_wealth_share", "owner_fraction_top1"]]).plot.bar(
    ax=ax, rot=0, color=["#263f4d", "#00796b", "#c16538", "#b39a58"])
ax.set_ylabel("%")
plt.show()
```

| Medida de riqueza | EE. UU. | A. Con ajuste | B. Sin riesgo empresarial | C. Igual probabilidad de ser propietario |
|---|---:|---:|---:|---:|
| Gini | 0.830 | 0.865 | 0.858 | 0.860 |
| Participación del 1% más rico | 35.10% | 22.69% | 17.39% | 19.14% |
| Participación de los propietarios | 51.13% | 51.13% | 47.01% | 15.16% |

**Un Gini elevado puede coexistir con una concentración demasiado baja en el percentil más rico.** Al eliminar el riesgo, la participación del 1% más rico cae 5.31 puntos porcentuales. Al igualar la probabilidad de ser propietario entre los dos tipos de hogares, cae considerablemente la proporción de la riqueza en manos de los propietarios. Estas comparaciones se hacen dentro de un mismo modelo. Los datos no identifican el efecto causal de poseer una empresa.

## 5. Estime un parámetro declarado en el archivo

Pruebe otra restricción. Mantenga la misma proporción de propietarios en ambos grupos y conserve los factores de descuento de 0.85 y 0.91 que figuran en el archivo. Estime únicamente la proporción de hogares pacientes con la razón capital/producto. Reserve las demás observaciones para evaluar el ajuste. Consulte `fit.history` para ver cada equilibrio calculado, incluidos los que se usan para aproximar derivadas.

```python
restricted = pm.load(source, params={"risk": .04})
fit = restricted.estimate(targets=observed, moments=("capital_output",),
                          bounds={"weight": (.15, .50)})
print(fit.validate(strict=True).passed, fit.params, fit.rank)
print(fit.moments.loc[["capital_output", "owner_wealth_share", "top1_share"]])
```

La proporción estimada es de aproximadamente 26.86%. Esta economía reproduce la razón capital/producto, pero asigna a los propietarios apenas 13.01% de la riqueza. Evalúe por separado la precisión de la solución numérica y el ajuste a los datos. Antes de aumentar la dispersión de los rendimientos, revise en cada grupo la masa de probabilidad en el último nodo de activos y los errores de la ecuación de Euler.

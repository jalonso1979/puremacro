> 🇬🇧 [English](../ha_estimation.md) · 🇪🇸 Español

# ¿Puede un modelo con un activo explicar la concentración de la riqueza en Estados Unidos?

[Descargar el cuaderno](tutorials/ha_estimation.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Un modelo puede aproximar bien el acervo de capital y asignar al 1% más rico apenas una décima parte de la proporción de riqueza que le corresponde en los datos. Para entenderlo, estime dos parámetros de la [economía de Aiyagari](dp_ha.md). Reserve la participación del 1% más rico para evaluar el resultado después de la estimación.

Ejecute los bloques en orden con esta versión instalada. Si trabaja con el código fuente, ejecute `python -m pip install -e .` desde la raíz del proyecto. El paquete incluye los datos agregados. El modelo calcula directamente las masas de probabilidad sin sortear hogares ni historias individuales.

## 1. Identifique qué mide cada observación

Use dos fuentes de Estados Unidos para 2022. La [Penn World Table 11.0](https://doi.org/10.34894/FABVLR) aporta la razón entre capital y PIB anual por el lado de la producción (`cn/cgdpo`, ambos a paridades de poder adquisitivo corrientes), el complemento de la participación laboral y la depreciación. La [Survey of Consumer Finances de la Reserva Federal](https://www.federalreserve.gov/econres/scfindex.htm) mide el **patrimonio neto de las familias**, que incluye vivienda, activos financieros y deudas. Las cinco imputaciones describen a las mismas 4,595 familias del archivo público. Calcule cada estadístico ponderado por separado en cada imputación y promedie las cinco estimaciones.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import pandas as pd
import puremacro as pm
from puremacro import dp
from puremacro.models.wealth_targets import wealth_targets

observed = wealth_targets()
survey_se = pd.Series(observed.attrs["standard_errors"])
print(pd.DataFrame({"USA_2022": observed, "SCF_SE": survey_se}).round(5))
print(observed.attrs["sources"]["scf"]["definition"])
print(wealth_targets(floor_negative=True)["wealth_gini"])
```

El Gini baja de 0.8298 a 0.8246 al reemplazar los patrimonios negativos por cero. El ejercicio inicial conserva las deudas. `SCF_SE` mide la incertidumbre de muestreo e imputación con las ponderaciones de réplica oficiales. Para la razón capital/producto no se dispone de un error equivalente de la encuesta. La serie también incluye en `attrs` la matriz de covarianza de la encuesta, las direcciones de las fuentes y sus sumas de verificación. Para reproducir los agregados, consulte `tools/reference_validation/wealth_targets.py` en el repositorio.

En el modelo, los hogares solo tienen un activo, el capital productivo. Usamos el patrimonio neto como aproximación para comparar distribuciones. La cobertura del patrimonio familiar difiere de la del capital nacional. Además, un corte transversal puede diferir de la distribución de largo plazo. Ambas diferencias pueden contribuir a las discrepancias que encontraremos.

## 2. Especifique la economía anual

```python
path = files("puremacro.dp").joinpath("_examples/aiyagari.mod")
text = path.read_text()
print(text.split("transition;")[0])
fixed = dict(alpha=observed.attrs["alpha"], delta=observed.attrs["delta"],
             rho=.95, amax=400, nodes=240)
loaded = pm.load(path, params=fixed)
print(loaded.spec.explain())
```

El archivo contiene una transición. La estimación usa solo el equilibrio estacionario inicial. Fije la participación del capital y la depreciación en los valores de la PWT. Mantenga la aversión al riesgo en 2 como indica el archivo, fije la persistencia del logaritmo del ingreso laboral en 0.95 y el límite de endeudamiento en cero. Estos son supuestos del modelo. La aproximación de Rouwenhorst con tres estados describe el logaritmo del ingreso laboral con innovaciones de desviación estándar \(\sigma\).

Para cada combinación del factor de descuento \(\beta\) y \(\sigma\), PureMacro reconstruye el proceso del ingreso y busca los precios que equilibran el mercado de capital. El método de la malla endógena produce una regla continua de ahorro. La interpolación lineal reparte la masa entre nodos vecinos de activos. Al resolver las ecuaciones estacionarias de flujo se obtiene la distribución conjunta de los activos **actuales** y el ingreso. Sume sobre los estados de ingreso para obtener los pesos del Gini y las participaciones de riqueza. Si un percentil divide un nodo, cuente solo la fracción correspondiente. `nonpositive_share` mide la proporción con activos actuales menores o iguales a cero y `constrained_share` la que elige el límite de endeudamiento para el siguiente periodo.

## 3. Estime dos parámetros y reserve cuatro momentos

Minimice la suma de los cuadrados de los errores relativos en capital/producto y en el Gini. En este ejercicio cada escala \(s_j\) es igual a su observación \(d_j\), por lo que errores proporcionales iguales tienen el mismo costo.

\[
Q(\beta,\sigma)=\sum_{j\in J}\left(\frac{m_j(\beta,\sigma)-d_j}{s_j}\right)^2.
\]

```python
selected = ("capital_output", "wealth_gini")
units = {name: float(observed[name]) for name in selected}
bounds = {"beta": (.84, .94), "sigma": (.12, .28)}
design = dict(targets=observed, bounds=bounds, moments=selected, scales=units)
fit = loaded.estimate(**design)
print(fit.summary())
print(fit.history.query("phase == 'search'").round(6))
```

Los intervalos son restricciones ilustrativas. Por omisión, `start` usa los puntos medios. Pruebe otro punto inicial con `start={"beta": .85, "sigma": .26}`. Si omite `scales`, todas las escalas valen uno. Los momentos reservados aparecen sin escala ni contribución a la función objetivo. Provienen de la misma encuesta y pueden estar correlacionados con el Gini.

Se obtiene aproximadamente \(\beta=0.8872\) y \(\sigma=0.28\). **La dispersión alcanza su cota superior.** La razón capital/producto es 3.266 frente a 3.275, pero el Gini es 0.535 frente a 0.830. El 1% más rico posee 3.77% de la riqueza en el modelo frente a 35.10% en la encuesta. La mitad con menor patrimonio posee 10.66% frente a 2.20%.

## 4. Distinga la precisión del equilibrio del ajuste a los datos

```python
ss = fit.steady_state
print(ss.summary())
print(fit.jacobian)
print(fit.singular_values, fit.metadata["jacobian_relative_change"])
numerical = fit.validate(required=["market", "stationarity", "identification"])
empirical = fit.validate(tolerances={"scaled_residual": .05})
print(numerical.passed, empirical.passed)
print(*[c for c in empirical.checks if c.status == "fail"], sep="\n")
```

Espere `True False`. Los mercados se equilibran y la máxima desviación de la ecuación de Euler es de unos \(8\times10^{-5}\). El Gini incumple el requisito de que ambos errores relativos sean de 5% o menos. Ese 5% es un criterio del ejercicio y carece de interpretación muestral.

Cada entrada de `jacobian` mide cómo cambia un momento al volver a resolver el modelo después de variar un parámetro. Para examinar el rango y el condicionamiento, divida las filas por las escalas de los momentos y multiplique las columnas por las amplitudes de los intervalos de los parámetros. La matriz tiene rango dos y un número de condición cercano a 21.4. El último diagnóstico compara diferencias finitas con paso `step` y con la mitad de ese paso. En las cotas las diferencias se calculan hacia el interior. El rango local completo no garantiza que el óptimo global sea único ni justifica errores estándar en una frontera. `history` incluye las evaluaciones para derivadas y la solución final. `max_evals` limita solo las evaluaciones de búsqueda.

## 5. Revise la aproximación del ingreso laboral

Conserve la malla de activos y las observaciones. Modifique una declaración y vuelva a estimar.

```python
five = text.replace("rho,sigma,3", "rho,sigma,5")
alt = dp.estimate_ha(five, params=fixed, **design)
print(alt.params, alt.active_bounds)
comparison = pd.DataFrame({"SCF": observed, "n_z=3": fit.moments.fitted,
                            "n_z=5": alt.moments.fitted}).drop("capital_output")
ax = comparison.iloc[::-1].plot.barh(figsize=(8, 4), width=.74,
                                    color=["#273554", "#069687", "#E39E35"])
ax.set_xlim(0, 1)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

Con cinco estados de ingreso, el Gini estimado sube a 0.577 y la participación del 1% más rico a 6.10%. Ambas discrepancias siguen siendo grandes. En cada fila se modifica un solo aspecto del ejercicio y se vuelven a estimar los dos parámetros.

| Cambio frente al caso con tres estados | Factor de descuento | Capital/producto | Gini |
|---|---:|---:|---:|
| Caso inicial | 0.8872 | 3.266 | 0.5352 |
| `nodes=480` en vez de 240 | 0.8872 | 3.267 | 0.5347 |
| Siete estados de ingreso | 0.8843 | 3.256 | 0.5894 |
| Subir la cota de `sigma` a 0.35 | 0.8745 | 3.259 | 0.5506 |
| Bajar `units["wealth_gini"]` a 0.10 | 0.8560 | 2.576 | 0.5366 |

Al dar más peso a la desigualdad, el modelo sacrifica mucho ajuste en capital/producto a cambio de una mejora pequeña en el Gini. Refinar solo la malla de activos explica poco de la discrepancia. Si el ahorro alcanza el máximo numérico de la malla, la estimación se detiene. Aumente `amax` y refine `nodes` a la vez antes de comparar resultados.

**Ejercicio.** Añada `top10_share` a `selected`, reconstruya `units` y `design` y repita la estimación. ¿Disminuye la discrepancia para el 1% más rico? Para examinar la economía estimada sin volver a ajustar parámetros, `dp.ha_moments(fit.model)` calcula de nuevo los seis estadísticos. En una economía con oferta neta de bonos igual a cero falta el denominador positivo para las participaciones de riqueza, por lo que queda fuera del alcance de este estimador.

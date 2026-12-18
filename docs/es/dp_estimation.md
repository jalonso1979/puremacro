> 🇬🇧 [English](../dp_estimation.md) · 🇪🇸 Español

# 10. Estimar un programa dinámico con historias laborales

[Descargar el cuaderno](tutorials/dp_estimation.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

¿Bastan diez observaciones por trabajador para estimar la probabilidad de encontrar empleo, el riesgo de perder un puesto reciente y el coste de subir la prestación por desempleo? Generaremos un panel **sintético**, recuperaremos dos parámetros conocidos mediante tres estimadores y cuantificaremos la incertidumbre sobre una reforma.

Ejecuta los bloques de Python en orden. Usaremos el ejemplo instalado `job_flows.mod`, las [declaraciones de Bellman](dp_modfiles.md), las [derivadas implícitas](dp_sensitivity.md), NumPy, pandas y Matplotlib. Para aplicar el procedimiento a datos propios, comprueba primero sus unidades, el calendario de observación y el diseño muestral.

## 1. Establecer una referencia poblacional

El estado `status` vale 0 en desempleo, 1 en un empleo reciente y 2 en un empleo con antigüedad. Quien acaba de conseguir trabajo gana 1, pierde su puesto con probabilidad `sep` y adquiere antigüedad con probabilidad 0.25. Quien tiene antigüedad gana 1.3 y afronta la mitad del riesgo de despido. Los desempleados cobran `b` y pueden incurrir en un coste de utilidad para aumentar la probabilidad de contratación de 0.15 a `find`. Un impuesto endógeno financia las prestaciones.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("job_flows.mod").read_text()
print(source)
truth = {"find": .59, "sep": .105}
population = dp.solve_mod(source, params=truth)
print(population.aggregates, population.prices)

f, s = truth["find"], truth["sep"]
relative = np.array([(s+.25)/f, 1., .5/s])
mass = relative / relative.sum()
np.testing.assert_allclose(population.distribution.ravel(), mass)
np.testing.assert_allclose(population.aggregates["Hires"], mass[0]*f)
```

Con estos parámetros todos los desempleados buscan trabajo intensamente. Normaliza la masa de trabajadores recientes a uno. El equilibrio de flujos implica \(0.25=0.5s\,N_2\) para los puestos con antigüedad y \(fN_0=s+0.25\) para los recientes. Al normalizar las tres masas obtenemos una comprobación independiente del resultado numérico. `Hires` mide un **flujo incondicional** por persona y periodo. Su cociente con `U` es la probabilidad de contratación condicionada al desempleo.

## 2. Medir los momentos y su incertidumbre muestral

Observamos a 5,000 trabajadores independientes durante diez periodos y registramos ambos extremos de cada transición. Primero construimos un vector por trabajador. Después estimamos la covarianza de la media muestral de esos vectores. Así admitimos cualquier correlación temporal entre las diez observaciones de una misma persona.

```python
panel = population.simulate(5000, 10, seed=401, record=["status", "status(+1)"])
job, following = panel["status"], panel["status(+1)"]
worker = pd.DataFrame({
    "U": (job == 0).mean(axis=1),
    "Senior": (job == 2).mean(axis=1),
    "Hires": ((job == 0) & (following == 1)).mean(axis=1),
})
targets = worker.mean()
V = worker.cov() / len(worker)
print(pd.DataFrame({"target": targets, "se": np.sqrt(np.diag(V))}))
```

El estimador recibe la **covarianza de los momentos estimados**, con el ajuste por tamaño de muestra ya incorporado. Dividir de nuevo entre 50,000 subestimaría mucho la incertidumbre. Los choques comunes, la agrupación por hogares, los pesos muestrales y los paneles desequilibrados requieren un cálculo adaptado al diseño. Si el fichero acaba en el periodo 10 y no contiene el sucesor de la última fila, usa los nueve pares consecutivos observados de cada trabajador.

## 3. Ajustar los momentos exactos del modelo

Las claves de `bounds` seleccionan los parámetros. El archivo da los valores iniciales de 0.55 y 0.12. Puedes cambiarlos con `start` y modificar los parámetros fijos con `params`. Cada evaluación resuelve el modelo, incluido el impuesto, y diferencia la solución manteniendo el soporte de la política.

```python
bounds = {"find": (.35, .70), "sep": (.07, .17)}
fit = dp.estimate_mod(source, targets=targets, bounds=bounds, covariance=V)
print(fit.summary())
print(fit.jacobian)
print(fit.singular_values)
assert fit.rank == 2 and not fit.active_bounds
assert np.all(abs(fit.params - pd.Series(truth)) < 3*fit.stderr)
```

Las estimaciones son aproximadamente **0.58637** y **0.10325**, con errores estándar de 0.00703 y 0.00183. Tenemos tres momentos y dos incógnitas. Ponderando por la inversa de la covarianza, el criterio mínimo es \(J\approx0.235\), con un grado de libertad y \(p\approx0.628\). Los datos sintéticos ofrecen poca evidencia contra la restricción adicional. El contraste no demuestra que el modelo sea verdadero.

Para el residuo \(r=m(\theta)-\hat m\) minimizamos \(r'Wr\). Por defecto se usa \(W=V^{-1}\) o la identidad cuando falta `covariance`. Puedes especificar una matriz `weight` definida positiva. Los DataFrames se ordenan por los nombres de los momentos y las matrices sin etiquetas siguen el orden de `targets`. Si \(G=\partial m/\partial\theta'\), la covarianza de los parámetros es

\[
D V D',\qquad D=(G'WG)^{-1}G'W.
\]

Esta aproximación local presupone momentos correctamente especificados, una covarianza muestral válida, un óptimo interior e identificación local diferenciable. Se descompone en valores singulares la matriz \(R G\,\mathrm{diag}(h)\), donde \(R'R=W\) y \(h\) contiene las amplitudes de los intervalos paramétricos. El rango numérico usa un umbral relativo de \(\sqrt{\epsilon_{\rm máquina}}\). El rango completo permite que haya identificación débil u otra solución en una región distinta. El contraste `J` requiere ponderación automática por la inversa de la covarianza y más momentos que parámetros.

Si el modelo está guardado en disco, puedes pasar la tabla por trabajador directamente a `puremacro.load(path).estimate(data=worker, bounds=bounds, covariance=V)`. La interfaz calcula las medias por columna. Tú aportas la covarianza muestral. El comando `python -m puremacro.dp job_flows.mod --fit design.json` permite un ajuste exacto con los campos JSON `targets` y `bounds` y los campos opcionales `start`, `weight`, `covariance` y `max_evals`. Conserva el orden de los momentos en todas las matrices.

## 4. Calcular el coste de una reforma y representar la incertidumbre

Subimos la prestación de 0.45 a 0.50, mantenemos fijos los parámetros estimados y resolvemos las dos economías estacionarias. El error estándar de cada diferencia emplea la resta de los gradientes respecto a los parámetros. Ambas predicciones comparten las mismas estimaciones.

```python
reform = fit.counterfactual({"b": .50})
print(reform.loc[["tax", "U", "E[V]"]])
np.testing.assert_allclose(reform.loc["tax", "change"],
                           .05 * reform.loc["U", "baseline"] / reform.loc["Payroll", "baseline"])

benefits = np.round(np.linspace(.30, .70, 9), 2)
experiments = [fit.counterfactual({"b": b}) for b in benefits]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for ax, name, units, title in zip(axes, ["tax", "E[V]"], [100, 1],
                                 ["Impuesto salarial (pp)", "Utilidad esperada de por vida"]):
    y = units * np.array([r.loc[name, "change"] for r in experiments])
    se = units * np.array([r.loc[name, "std_error"] for r in experiments])
    ax.axhline(0, color="0.7", lw=.8)
    ax.axvline(.45, color="0.6", ls="--", lw=1)
    ax.errorbar(benefits, y, yerr=1.96*se, color="#006b72", marker="o", capsize=4)
    ax.set(title=title, xlabel="Prestación por periodo")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Cambio respecto a b = 0.45 con intervalos puntuales al 95%")
plt.show()
```

El impuesto aumenta unos **0.413 puntos porcentuales**. El desempleo permanece constante porque quienes buscan trabajo mantienen el esfuerzo intensivo. La utilidad esperada de por vida de una persona extraída de la población estacionaria aumenta en unas 0.119 unidades. Los intervalos reflejan la incertidumbre de los dos parámetros estimados. Excluyen la incertidumbre sobre los parámetros fijos, la selección de equilibrio y el propio modelo. Esta comparación de estados estacionarios omite la transición.

## 5. Aplicar el método de momentos simulados

Podemos calcular los mismos observables a partir de historias simuladas. Aquí contamos con una solución exacta como referencia. En otras aplicaciones los momentos pueden requerir toda la historia individual. `DPSimulation` inicializa paneles independientes con la distribución de equilibrio y reutiliza las mismas secuencias aleatorias al cambiar los parámetros. Esta técnica se conoce como números aleatorios comunes.

```python
record = ["status==0", "status==2", "(status==0)*(status(+1)==1)"]
design = dp.DPSimulation(record, n_agents=1500, periods=10, replications=3, seed=12)
smm = dp.estimate_mod(source, bounds=bounds, simulation=design,
                      targets=dict(zip(record, targets)), covariance=V.to_numpy())
print(smm.summary())
print(design.sample(dp.solve_mod(source, params=smm.params.to_dict())))
```

Sin una función adicional, el estimador toma la media de cada expresión de `record`. Las estimaciones estarán cerca de 0.5934 y 0.1064. En este ajuste `covariance` fija la matriz de ponderación. La columna `mc_se` indica la desviación estándar entre réplicas independientes dividida por la raíz cuadrada del número de réplicas, para los parámetros estimados. Tres réplicas ilustran el cálculo, aunque dan una medida imprecisa del ruido de simulación.

## 6. Inferir los parámetros mediante una regresión auxiliar

Supón que un estudio laboral publica los coeficientes de un modelo lineal de probabilidad que predice el desempleo futuro mediante el desempleo actual y una constante. Estimamos esa misma regresión por separado en cada panel simulado. La **inferencia indirecta** ajusta la media de los coeficientes simulados a sus equivalentes empíricos.

```python
def auxiliary(panel):
    x = (panel["status"] == 0).astype(float).ravel()
    y = (panel["status(+1)"] == 0).astype(float).ravel()
    X = np.column_stack([np.ones(len(x)), x])
    (alpha, rho), _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < 2:
        raise ValueError("Deben observarse ambos grupos laborales")
    return {"alpha": alpha, "rho": rho}

observed = auxiliary(panel)
aux_design = dp.DPSimulation(["status", "status(+1)"], n_agents=1500,
                             periods=10, statistics=auxiliary, replications=3, seed=12)
indirect = dp.estimate_mod(source, bounds=bounds, targets=observed, simulation=aux_design)
print(indirect.summary())
print(pd.DataFrame({"truth": truth, "exact": fit.params, "SMM": smm.params,
                    "indirect": indirect.params}))
```

La constante mide la tasa de separación entre **todos** los ocupados. Al existir protección por antigüedad, esta tasa es menor que la probabilidad estructural de perder un puesto reciente. La pendiente mide la diferencia en el riesgo de desempleo futuro entre quienes hoy están desempleados y quienes trabajan. Las estimaciones indirectas de 0.5931 y 0.1057 recuperan los parámetros subyacentes usando solo esos dos coeficientes.

## Ejercicios y soluciones razonadas

### A. Recuperar las tasas sin optimizar

Deduce las tasas a partir de la constante y la pendiente. Explica por qué pueden diferir de las estimaciones simuladas.

**Solución.** Denota los coeficientes por \(a,r\). Entonces \(a+r=1-f\). El equilibrio de flujos implica \(a=(s+.25)/(1+.5/s)\). Toma la raíz positiva de la ecuación cuadrática.

```python
a, r = observed["alpha"], observed["rho"]
analytical = pd.Series({"find": 1-a-r,
                        "sep": (a-.25 + np.sqrt((.25-a)**2 + 2*a))/2})
print(pd.DataFrame({"analytical": analytical, "indirect": indirect.params}))
np.testing.assert_allclose(analytical, indirect.params, atol=.02)
```

La inversión evalúa la relación poblacional en los coeficientes de la muestra. La inferencia indirecta usa paneles finitos y una malla de búsqueda finita. Aumenta el tamaño de las simulaciones, cambia su semilla independientemente de la muestra observada y vuelve a comparar las estimaciones.

### B. ¿Identifica la tasa de desempleo estacionaria el coste del esfuerzo?

**Solución.** Dentro de un régimen de política pura, el coste cambia la utilidad y deja intactas la decisión de búsqueda y la tasa de desempleo. Con un momento y un parámetro podemos tener rango cero. En el equilibrio mixto del [modelo de búsqueda](dp_sensitivity.md), la condición de indiferencia vincula el coste con el comportamiento. Para el segundo ajuste usaremos dos objetivos ilustrativos, un 24% de desempleo y un 25% de búsqueda intensiva entre los desempleados.

```python
flat = dp.estimate_mod(source, targets={"U": targets["U"]},
                       bounds={"cost": (.05, .20)}, covariance=[[V.loc["U", "U"]]])
print(flat.summary())
assert flat.rank == 0 and flat.stderr is None

search = examples.joinpath("search.mod").read_text()
print(dp.solve_mod(search).summary())
mixed = dp.estimate_mod(search, targets={"mu[0]": .24, "pi[0,1]": .25},
                        bounds={"cost": (.27, .33), "sep": (.09, .11)}, equilibrium=1)
print(mixed.summary())
print(mixed.counterfactual({"b": .61}).loc[["tax", "L"]])
assert mixed.rank == 2
```

El coste devuelto por el primer ajuste es simplemente el valor inicial. El segundo recupera un coste de 0.29630 y una tasa de separación de 0.10263. En ese equilibrio el impuesto baja un céntimo al subir la prestación un céntimo. Esta reacción difiere de la del modelo de flujos laborales, en el que la búsqueda intensiva permanece fija.

## Alcance y controles para investigación

- El ajuste exacto hereda los [límites de las sensibilidades](dp_sensitivity.md). Elige los equilibrios enumerados por índice, desde cero y en orden ascendente de precio. Cada punto evaluado debe superar los controles de diferenciabilidad y conservar el soporte inicial de la política. Un cambio de soporte detiene el ajuste. Prueba otros valores iniciales e intervalos con justificación económica. Estos controles no garantizan la unicidad global ni detectan todos los cambios intermedios.
- `stderr`, `covariance` y el contraste de sobreidentificación quedan sin calcular si falta la covarianza muestral, el rango es deficiente o algún parámetro queda a una millonésima de la amplitud de su intervalo de una cota. Una ponderación personalizada permite calcular errores estándar robustos de tipo sándwich y desactiva el contraste.
- La simulación requiere una única solución estacionaria con `simulate`. Se excluyen los horizontes finitos y la enumeración. La función auxiliar debe devolver de forma determinista los mismos nombres que `targets`. Adapta las dimensiones, el calendario y el tratamiento de datos faltantes al ejercicio empírico. Si los tamaños de panel difieren, comprueba el sesgo de muestra finita de los estimadores auxiliares no lineales.
- La simulación usa una búsqueda acotada por coordenadas. La última comparación desplaza cada parámetro en \(1/2048\) de su rango, respetando las cotas. La matriz `jacobian` simulada utiliza secantes con un semiancho predeterminado del 2.5% del intervalo, limitado por las cotas. Cambia `step` para evaluar la sensibilidad a esta ventana. El rango de las secantes y la búsqueda local no establecen identificación a través de saltos discretos.
- Las estimaciones simuladas carecen de errores estándar estructurales automáticos y de contraste `J`. `mc_se` requiere al menos dos réplicas. En los contrafactuales simulados usa cambios emparejados por réplica. Para medir la incertidumbre muestral, considera remuestrear las unidades observacionales independientes y repetir toda la estimación tratando explícitamente el ruido de simulación.
- `max_evals` limita las evaluaciones de búsqueda y excluye los controles posteriores. Agotar el presupuesto genera un error. Prueba varios puntos iniciales, examina residuos y momentos reservados para validación y comprueba el sentido económico de cada experimento.

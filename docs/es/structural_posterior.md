> 🇬🇧 [English](../structural_posterior.md) · 🇪🇸 Español

# ¿Puede un modelo estructural superar al pronóstico que repite el último dato?

[Descargar el cuaderno](tutorials/structural_posterior.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una regla monetaria puede seguir de cerca la tasa de interés y aun así empatar con un pronóstico sencillo. Estime un modelo neokeynesiano pequeño y sométalo a una prueba más exigente. Reserve diez años de observaciones reales y compare cada pronóstico con el último dato disponible.

Esta lección amplía el análisis de [modas posteriores y evidencia del modelo](dynare_posterior.md). Desde el directorio del proyecto instale la versión de desarrollo con `python -m pip install -e . matplotlib`. Los cálculos funcionan sin conexión. Solo la verificación externa opcional requiere Dynare.

## 1. Defina qué observa el modelo

Use tres series de Estados Unidos de los [datos de réplica de Smets y Wouters](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586). El crecimiento del PIB y la inflación del deflactor del PIB se miden como diferencias logarítmicas trimestrales multiplicadas por 100. La tasa de fondos federales se expresa en porcentaje trimestral. Conserve estas unidades.

El estado latente contiene la brecha del producto \(x_t\), la desviación de la inflación \(\pi_t\) y la desviación de la tasa de interés \(i_t\). Las ecuaciones de observación son

\[
g_t=0.45+x_t-x_{t-1},\qquad
p_t=0.8+\pi_t,\qquad
r_t=1.5+i_t .
\]

Las constantes son supuestos didácticos. El crecimiento mide la variación de la brecha alrededor de una tendencia fija. La brecha permanece sin observar. Una innovación positiva de demanda aumenta la brecha, un choque positivo de costos (llamado `supply`) eleva la inflación dada la brecha y la innovación de política afecta directamente la tasa de interés. La brecha y la inflación también dependen de las expectativas. Dentro del bloque `model`, `(+1)` indica la esperanza condicional de una variable futura según el modelo. La demanda de los hogares responde a la tasa real esperada.

```python
import numpy as np
import pandas as pd
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data

series = ["gdp_growth", "infl", "ffr"]
data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")[series]
train = data.loc[:"1994Q4"]
future = data.loc["1995Q1":]
assert (len(train), len(future)) == (116, 40)
program = """var gap infl_dev rate gdp_growth infl ffr;
varexo demand supply policy;
parameters habit beta lag_weight sigma slope persistence response activity;
habit=.6; beta=.9; lag_weight=.7; sigma=.1; slope=.05;
persistence=.8; response=1.5; activity=.2;
model(linear);
    gap = habit*gap(-1) + .25*gap(+1) - sigma*(rate-infl_dev(+1)) + demand;
    infl_dev = lag_weight*infl_dev(-1) + (1-lag_weight)*beta*infl_dev(+1) + slope*gap + supply;
    rate = persistence*rate(-1) + (1-persistence)*(response*infl_dev + activity*gap) + policy;
    gdp_growth = .45 + gap - gap(-1);
    infl = .8 + infl_dev;
    ffr = 1.5 + rate;
end;
shocks;
    var demand; stderr .5;
    var supply; stderr .25;
    var policy; stderr .25;
end;
varobs gdp_growth infl ffr;
estimated_params;
    persistence,.8,beta_pdf,.75,.08;
    stderr demand,.5,inv_gamma_pdf,.6,.25;
    stderr supply,.25,inv_gamma_pdf,.25,.1;
    stderr policy,.25,inv_gamma_pdf,.25,.1;
end;
estimation(order=1,mode_compute=8,mh_replic=0,cova_compute=1,first_obs=1,nobs=116,presample=4,lik_init=1,nograph);
"""
report = inspect_mod(program, ordered=True, data=train)
assert report.exit_code == 0, report.summary()
```

## 2. Estime la regla con los primeros 116 trimestres

La regla asigna un peso \(\rho\) (`persistence`) a la tasa anterior y \(1-\rho\) a la respuesta a la inflación y la brecha actuales. Los coeficientes de respuesta permanecen fijos. La distribución beta a priori de \(\rho\) tiene media 0.75 y desviación estándar 0.08. Cada desviación estándar de las innovaciones tiene su propia distribución gamma inversa a priori. Las cuatro distribuciones a priori son independientes. Las tres innovaciones estructurales también son independientes.

El filtro comienza en la distribución estacionaria y usa las primeras cuatro observaciones como historia previa. La verosimilitud considera 112 trimestres, desde 1967Q1 hasta 1994Q4. Al resolver el modelo en cada evaluación, la inercia de la regla afecta a **los tres** pronósticos.

```python
model = load_mod(program, command_mode="ordered")
fit = model.execute_mod_commands(ordered=True, data=train).estimation
print(fit.summary())
print(fit.metadata["score_rank"], fit.metadata["support_distance_sd"])
assert len(fit.log_scores) == 112
np.testing.assert_allclose(fit.curvature @ fit.local_covariance, np.eye(4), atol=1e-10)
```

| Estimación | PureMacro | Dynare 7.2 en Octave 11.3 |
| --- | ---: | ---: |
| Persistencia de la regla | 0.910915 | 0.910916 |
| Logaritmo de la verosimilitud en cada moda | −296.509944 | −296.509639 |
| Logaritmo de la densidad conjunta | −297.695976 | −297.695976 |
| Logaritmo de la verosimilitud marginal por Laplace | −308.493321 | −308.493219 |

Los optimizadores se detienen en modas ligeramente distintas. Al usar el mismo vector de parámetros de Dynare, las log verosimilitudes coinciden con un error menor a 1e−8. La prueba también resuelve de forma independiente las ecuaciones con expectativas, construye la covarianza conjunta de toda la serie histórica y verifica las contribuciones con una sola factorización gaussiana. El rango numérico de cuatro para las derivadas trimestrales de la log verosimilitud es un diagnóstico local. Puede haber otras modas o identificación débil.

La aproximación de Laplace describe el entorno de la moda. La distribución beta a priori también admite valores cercanos a uno que incumplen las condiciones de equilibrio. Por ejemplo, al cambiar la calibración a `persistence=.999;` queda una sola raíz estable para tres estados rezagados. PureMacro rechaza esta calibración. El cálculo conserva la densidad a priori original en la moda, sin ajustar la masa fuera de la región estable. La comparación sirve para verificar la implementación. Interprete con cautela las probabilidades globales de los modelos.

## 3. Evalúe el modelo en los 40 trimestres reservados

`score_holdout` recibe únicamente las nuevas filas. Para 1995Q1 comienza con la distribución del estado que se predijo al cierre de 1994Q4. Una vez observado 1995Q1, el filtro actualiza el estado antes de pronosticar 1995Q2. Los parámetros permanecen fijos en la moda. Cada llamada vuelve al final de la muestra de estimación. Proporcione filas consecutivas, en orden cronológico y con todas las variables observables.

Calcule la raíz del error cuadrático medio (RMSE) y compárela con la de un pronóstico que repite el último dato. El primer pronóstico de referencia debe usar 1994Q4.

```python
hold = fit.score_holdout(future)
last = data.shift(1).loc[future.index]
rmse = pd.DataFrame({
    "model": hold.forecast_errors.pow(2).mean().pow(.5),
    "lag": (future - last).pow(2).mean().pow(.5),
})
print(rmse.round(4))
print(hold.forecast_covariance.loc["1995Q1"].round(4))
one = fit.score_holdout(future.iloc[:1])
np.testing.assert_allclose(one.forecasts, hold.forecasts.iloc[:1])
```

El RMSE del crecimiento baja de 0.8206 a 0.6702. Para la inflación sube de 0.2280 a 0.2333 y para la tasa pasa de 0.1091 a 0.1140. Una persistencia estimada alta no garantiza mejores pronósticos de la tasa. Estas 40 comparaciones usan una sola versión de los datos históricos. Omiten la incertidumbre sobre los parámetros y no reconstruyen las cifras que se conocían en cada fecha. Por sí solas no prueban que las diferencias sean estadísticamente significativas.

## 4. Analice un error conjunto

Los errores de pronóstico pueden presentar covarianzas distintas de cero aun con choques independientes. Sea \(F_t\) su matriz de covarianza predictiva, \(e_t\) el vector de observaciones menos pronósticos y \(F_t=L_tL_t^\top\). La contribución conjunta a la log verosimilitud predictiva es

\[
\ell_t=-\tfrac12\left(3\log(2\pi)+2\sum_j\log L_{t,jj}
+\lVert L_t^{-1}e_t\rVert^2\right).
\]

Un valor más bajo indica una combinación observada menos probable según el modelo. `standardized_errors` divide cada error entre su propia desviación estándar marginal. Con `conditional_log_scores`, cada variable se condiciona en las que la preceden dentro de ese trimestre. Invierta el orden.

```python
first = hold.conditional_log_scores()
reverse = hold.conditional_log_scores(order=series[::-1])
worst = hold.log_scores.idxmin()
print(worst, hold.log_scores.loc[worst], hold.log_scores.sum())
print(pd.DataFrame({"z": hold.standardized_errors.loc[worst],
                    "first": first.loc[worst], "reverse": reverse.loc[worst]}))
for terms in (first, reverse):
    np.testing.assert_allclose(terms.sum(axis=1), hold.log_scores, atol=1e-10)

import matplotlib.pyplot as plt
ax = hold.standardized_errors.plot(figsize=(9, 3))
ax.axhline(0, color="black", lw=.6)
ax.axvline(hold.log_scores.index.get_loc(worst), color="gray", ls="--")
ax.set_ylabel("z")
plt.tight_layout()
plt.show()
```

La contribución conjunta más baja corresponde a 2000Q2. El modelo subestima el crecimiento en cerca de 1.19 puntos y sobrestima la inflación en 0.57. Cuando el crecimiento aparece primero, su contribución es −1.6103. Cuando aparece al final, su contribución condicional es −1.9485. Ambos órdenes dan −2.6741 en total. Las contribuciones individuales dependen del orden de condicionamiento y de las unidades. No identifican el choque estructural que originó el error.

**Ejercicio.** Conserve las fechas de estimación y las distribuciones a priori. Aumente la respuesta monetaria a la inflación de 1.5 a 1.8, estime de nuevo y compare tanto la aproximación de Laplace en la muestra de estimación como la suma de las 40 contribuciones predictivas fuera de muestra. ¿Qué criterio favorece la respuesta más fuerte? Si usa el periodo reservado para seleccionar la especificación, deja de ser una prueba final independiente.

Para reproducir la comparación externa desde el directorio del proyecto, elija un nuevo directorio de salida y use `--dynare` para indicar dónde se encuentra `dynare.m`. El programa utiliza únicamente las observaciones de la muestra de estimación.

```bash
python tools/reference_validation/export_dynare_structural.py native-policy --dynare /path/to/dynare/matlab
```

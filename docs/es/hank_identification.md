> 🇬🇧 [English](../hank_identification.md) · 🇪🇸 Español

# ¿Permite el consumo agregado identificar el riesgo de los hogares?

En un experimento monetario sintético, cuatro respuestas agregadas dejan
**8 de 21** economías candidatas sin rechazar. Al añadir la desviación
estándar del logaritmo del consumo de los hogares quedan **2**. Ambas tienen
persistencia de la productividad individual de 0.966. La dispersión de su
logaritmo es 0.50 en una y 0.55 en la otra. La primera generó el objetivo.
El resultado depende de la precisión de las mediciones y de la malla.

## Comparar dos economías

El [modelo de un activo](hank_equilibrium.md) calibra el factor de descuento
y la desutilidad del trabajo para mantener los activos en 5.6 y el trabajo
efectivo en 1. El intercepto de la regla de Taylor cae 25 puntos base.
Cada trimestre la reducción se multiplica por 0.61. Las primeras cuatro
cifras son **desviaciones en niveles** en los periodos 0, 1, 4 y 8.
La quinta es la desviación estándar poblacional del logaritmo natural del
consumo antes del choque, ponderada por la distribución estacionaria.

```python
import numpy as np
import pandas as pd
from puremacro.models import (
    calibrate_one_asset_hank, solve_one_asset_hank, hank_consumption_moments,
)
from puremacro.structural import MomentTargets, test_moment_candidates

def predict(sigma):
    ss = calibrate_one_asset_hank(n_a=100, n_e=3, sigma_e=sigma)
    path = solve_one_asset_hank(ss, horizon=40, nonlinear=True)
    return hank_consumption_moments(path)

predictions = pd.DataFrame({s: predict(s) for s in (.50, .55)}).T
predictions.index.name = "sigma_e"
print(predictions)
```

Este ejemplo toma la primera predicción como objetivo exacto en la misma
malla. Se especifica la **covarianza de los momentos medidos**. Aquí los
errores son gaussianos, la covarianza es conocida por construcción y
el error del momento de los hogares es independiente de los agregados.

```python
sd = np.array([4e-5, 3.5e-5, 2e-5, 1e-5, .015])
corr = np.eye(5)
dates = np.array([0, 1, 4, 8])
corr[:4, :4] = .65 ** np.abs(dates[:, None] - dates)
cov = np.outer(sd, sd) * corr
for q in (4, 5):
    models = predictions.iloc[:, :q]
    target = MomentTargets(models.loc[.50], cov[:q, :q], tuple(models.columns))
    test = test_moment_candidates(
        target, models, source="fixed predictions", calibration="gaussian_known"
    )
    assert .50 in test.inner
    print(test.to_frame()[["statistic", "critical_value", "pvalue", "accepted"]])
```

La prueba compara la distancia al cuadrado en unidades del error conjunto
de medición con el percentil 95 de una distribución ji cuadrada con $q$
grados de libertad. Cada fila especifica una hipótesis completa. Se usan
las $q$ restricciones. Añadir un momento también eleva el valor crítico,
por lo que los conjuntos pueden no estar anidados. Una fila con valores
faltantes queda sin resolver. Un MultiIndex permite variar varios parámetros.

Para un radio de error numérico dado, `inner` contiene las economías que
se conservan en toda la bola y `outer` añade las que quedan sin resolver.
Véase [error numérico en las pruebas de momentos](bounded_moments.md).
Las restricciones de los hogares y los intervalos de interpolación pueden
cambiar entre candidatos. La inferencia se limita a los puntos evaluados.
El [gradiente monetario](hank_adjoint.md) mantiene fijas las preferencias
y la distribución inicial.

## ¿Qué cambia al refinar las mallas?

Se recalibran 7 valores de dispersión entre 0.35 y 0.65 y 3 de persistencia
(0.94, 0.966, 0.98). El objetivo sin ruido usa 500 nodos de activos,
21 estados de productividad y 240 trimestres. La comparación principal
usa 240 nodos, 11 estados y 120 trimestres. El límite de activos es 600.

| Prueba al 5% | Agregados | Con dispersión del consumo |
|---|---:|---:|
| Sin rechazar, mitad de las desviaciones estándar | 2 | 0 |
| Sin rechazar, medición base | 8 | 2 |
| Sin rechazar, doble de las desviaciones estándar | 16 | 9 |
| Sin rechazar en toda la bola de sensibilidad, medición base | 4 | 1 |
| Sin resolver en ese ejercicio de sensibilidad | 8 | 4 |

El radio es la distancia máxima al reducir por separado la malla a
120 nodos de activos, 7 estados o 40 trimestres. En el punto generador,
la prueba agregada da un radio de 0.48 y la distancia al objetivo más fino
es 2.12. **Aquí la comparación con mallas más gruesas subestima la
discrepancia.** Pasar de 12 a 40 trimestres cambia 40 de 84 decisiones
agregadas. Pasar de 40 a 120 no cambia ninguna de 84. Ampliar de 7 a 11
estados cambia 16 de 126. Duplicar los nodos de activos de 120 a 240 no
cambia ninguna de 126.

Con los errores gaussianos anteriores, la probabilidad teórica de conservar
los parámetros generadores es 95% si las mallas coinciden. Frente al
objetivo más fino baja a 64.1% con cuatro momentos y 67.2% con cinco.
En un ejercicio exploratorio con 21 estados en las economías candidatas,
ambas regresan a cerca del 95%. En ese caso coinciden las discretizaciones
de la productividad. Otro objetivo con 31 estados requirió ampliar la
malla de activos porque el límite original generaba un peso de interpolación
negativo. Una masa ínfima en el último nodo puede ocultar este problema.

## Reproducir el estudio

Desde el repositorio con las dependencias básicas instaladas, ejecute

```sh
python -m tools.reference_validation.hank_identification.analyze /tmp/hank-study
```

Abra `identification.html` en ese directorio. El comando reproduce los
cálculos a partir de los momentos almacenados e incluye 5,000 simulaciones
pareadas. El directorio `tools/reference_validation/hank_identification/`
contiene el diseño, los intentos fallidos, las sumas de verificación y los
pasos para resolver de nuevo el modelo. `initial_preferences=(beta, vphi)`
cambia el punto de partida de la calibración. La extracción de momentos
no lineales recalcula todas las decisiones para verificar las identidades
contables y la malla de activos. Estas pruebas no establecen unicidad del
equilibrio ni convergencia al riesgo continuo.

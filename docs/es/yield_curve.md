> 🇬🇧 [English](../yield_curve.md) · 🇪🇸 Español

# Modelos Dinámicos de Curva de Rendimientos Nelson–Siegel y Svensson

`puremacro.asset_pricing.yield_curve` implementa las cargas factoriales paramétricas, la estimación en dos etapas por MCO transversales + VAR(1) (Diebold y Li 2006), la máxima verosimilitud en espacio de estados mediante el filtro de Kalman (Diebold, Rudebusch y Aruoba 2006) y el pronóstico multihorizonte de la curva de rendimientos. En tiempo de ejecución solo requiere NumPy, SciPy y pandas (con importación diferida de Matplotlib únicamente dentro de `.plot()`).

## Cargas Factoriales

Para un vencimiento $\tau > 0$ y una tasa de decaimiento $\lambda > 0$, las tres funciones base de Nelson–Siegel (1987) representan **nivel**, **pendiente** y **curvatura**:

$$y_t(\tau) = \beta_{1t} + \beta_{2t}\left(\frac{1 - e^{-\lambda \tau}}{\lambda \tau}\right) + \beta_{3t}\left(\frac{1 - e^{-\lambda \tau}}{\lambda \tau} - e^{-\lambda \tau}\right) + \varepsilon_t(\tau)$$

Svensson (1994) añade un cuarto factor de curvatura regido por una segunda tasa de decaimiento $\lambda_2 > 0$:

$$y_t(\tau) = \beta_{1t} + \beta_{2t}\left(\frac{1 - e^{-\lambda_1 \tau}}{\lambda_1 \tau}\right) + \beta_{3t}\left(\frac{1 - e^{-\lambda_1 \tau}}{\lambda_1 \tau} - e^{-\lambda_1 \tau}\right) + \beta_{4t}\left(\frac{1 - e^{-\lambda_2 \tau}}{\lambda_2 \tau} - e^{-\lambda_2 \tau}\right) + \varepsilon_t(\tau)$$

Cuando $\tau \to 0^+$, las cargas de Nelson–Siegel convergen a $(1, 1, 0)$ (la tasa instantánea corta equivale a $\beta_{1t} + \beta_{2t}$); cuando $\tau \to \infty$, convergen a $(1, 0, 0)$ (la tasa larga equivale a $\beta_{1t}$). Para $\lambda\tau < 10^{-2}$, la evaluación usa un desarrollo de Taylor de orden seis para evitar cancelación numérica cerca de $\tau \to 0^+$.

Con vencimientos expresados en meses, Diebold y Li (2006) fijan $\lambda = 0{,}0609$, lo que sitúa el máximo de la carga de curvatura en 30 meses sobre la malla estándar de 3 a 120 meses (el máximo continuo exacto de $(1 - e^{-x})/x - e^{-x}$ satisface $e^{x^*} = 1 + x^* + (x^*)^2$, con $x^* \approx 1{,}79328$ y $\tau^* = x^* / 0{,}0609 \approx 29{,}45$ meses; un máximo continuo exacto en 30 meses corresponde a $\lambda = x^* / 30 \approx 0{,}05978$).

```python
import numpy as np
import pandas as pd
from puremacro.asset_pricing.yield_curve import (
    nelson_siegel_loadings,
    svensson_loadings,
    fit_dns,
    forecast_dns,
)

taus = np.array([3.0, 6.0, 12.0, 24.0, 36.0, 60.0, 84.0, 120.0])
L_ns = nelson_siegel_loadings(taus, lam=0.0609)
L_sv = svensson_loadings(taus, lam1=0.0609, lam2=0.02)
print("NS loadings shape:", L_ns.shape, "Svensson shape:", L_sv.shape)
```

## Estimación en Dos Etapas (Diebold y Li 2006) y Pronóstico

`fit_dns(..., method="two_step")` extrae los factores latentes $\hat{f}_t$ periodo a periodo mediante MCO transversales con `lam` fijo, y luego estima un modelo `VAR(1)` (vía `puremacro.var.estimate.estimate_var`) o procesos `AR(1)` univariados independientes por factor (`factor_dynamics="var1" | "ar1"`). `forecast_dns(res, horizon)` itera hacia adelante $\hat{f}_{T+h|T} = \hat{c} + \hat{A}\hat{f}_{T+h-1|T}$ y transforma los factores en rendimientos previstos $\hat{y}_{T+h|T} = \Lambda(\hat{\lambda})\hat{f}_{T+h|T}$.

```python
rng = np.random.default_rng(7)
T = 120
A_true = np.diag([0.94, 0.88, 0.78])
mu_true = np.array([4.5, -1.2, 0.5])
c_true = (np.eye(3) - A_true) @ mu_true
Q_true = np.diag([0.04, 0.05, 0.06])

f = np.empty((T, 3))
f[0] = mu_true
for t in range(1, T):
    f[t] = c_true + A_true @ f[t - 1] + rng.multivariate_normal(np.zeros(3), Q_true)

dates = pd.date_range("2014-01-01", periods=T, freq="MS")
yields_df = pd.DataFrame(
    f @ L_ns.T + rng.normal(0.0, 0.03, size=(T, len(taus))),
    index=dates,
    columns=[f"y_{int(t)}m" for t in taus],
)

res_ts = fit_dns(yields_df, taus, lam=0.0609, method="two_step", factor_dynamics="var1")
print(res_ts.summary())

fc_ts = forecast_dns(res_ts, horizon=12)
print(fc_ts.to_frame().head(3).round(4))
```

## Máxima Verosimilitud por Filtro de Kalman (Diebold, Rudebusch y Aruoba 2006)

`fit_dns(..., method="kalman")` estima conjuntamente el sistema en espacio de estados $(\lambda, A, \mu, Q, H)$ por máxima verosimilitud gaussiana empleando `puremacro.state_space.kalman_filter` y `kalman_smoother`, con inicialización estacionaria exacta $(a_0 = \mu, P_0 = \operatorname{dlyap}(A, Q))$, matriz diagonal de errores de medición $H$ y covarianza $Q$ parametrizada vía Cholesky.

```python
res_kf = fit_dns(yields_df, taus, lam=0.0609, method="kalman", factor_dynamics="var1")
print("Kalman status:", res_kf.status, "lam_hat:", round(res_kf.lam, 5), "loglik:", round(res_kf.loglik, 2))
print(res_kf.to_frame("loadings").round(4))
```

## Diagnósticos, Validación y Límites de Alcance

- **Validación estricta (*fail-closed*)**: Los vencimientos no positivos o duplicados, rendimientos no finitos (nombrando las columnas afectadas), índices `DatetimeIndex` desordenados o duplicados, muestras insuficientes (`T < K + 3` para `VAR(1)`) y valores inválidos de $\lambda$ lanzan `ValueError` sin descartar filas silenciosamente.
- **Estado explícito**: `res.status` distingue `"ok"` (convergido y estacionario $\rho(A) < 1$), `"nonstationary_factors"` ($\rho(A) \ge 1$), `"boundary_stationarity"` ($\rho(A)$ retenido junto al círculo unitario en MV por Kalman) y `"not_converged"`.
- **Reportes y gráficas**: Tanto `DNSResult` como `DNSForecastResult` ofrecen `.summary()`, `.to_frame()`, `.to_markdown()`, `.to_latex()`, `.to_typst()` y `.plot()`.
- **Alcance metodológico**: Asume una tasa de decaimiento $\lambda$ constante a lo largo de la muestra, dinámica gaussiana estacionaria para la inicialización exacta del filtro de Kalman y paneles de rendimientos completos sin valores faltantes.

## Intervalo de predicción para el cambio de pendiente

En 7.0.0rc1, `forecast_contrast` cuantifica cuánto puede cambiar el diferencial entre las tasas a diez años y a tres meses del primer al sexto mes del pronóstico. Las columnas contienen los pesos por vencimiento y el índice indica los meses posteriores al último dato.

```python
weights = pd.DataFrame({"y_120m": [1.0, -1.0], "y_3m": [-1.0, 1.0]}, index=[6, 1])
change = res_ts.forecast_contrast(weights, level=0.90)
print(change.summary())
print(change.to_frame()[["initial_state_variance", "innovation_variance", "measurement_variance"]])
latent = res_ts.forecast_contrast(weights, observed=False)
assert latent.mean == change.mean and latent.std <= change.std
```

La predicción combina las covarianzas entre fechas y vencimientos. `observed=True` incorpora el error de medición de cada fecha. La incertidumbre del estado final entra en el ajuste de Kalman y vale cero en la estimación en dos etapas. El intervalo gaussiano se calcula dados los parámetros estimados. El informe técnico de diciembre deriva la varianza e ilustra el cálculo con el ejercicio original del Tesoro. [Informe técnico](https://www.researchgate.net/publication/418776106)

Si los vencimientos y las tasas de decaimiento generan cargas factoriales casi idénticas, `fit_dns` lanza `ValueError`. Esto puede suceder con dos tasas de decaimiento de Svensson muy cercanas. Revise el rango de vencimientos y ambos parámetros antes de usar el intervalo. La misma comprobación se aplica al generar un pronóstico a partir de un ajuste guardado.

## Comprobación fuera de muestra con rendimientos del Tesoro de EE. UU.

El ejercicio pronostica el diferencial entre las tasas a diez años y a tres meses con ocho vencimientos de la curva par del Tesoro. La muestra contiene el último dato publicado de cada mes entre enero de 2015 y diciembre de 2024. El primer ajuste utiliza 60 meses hasta diciembre de 2019. Cada mes se amplía la muestra y se evalúan los pronósticos contra los valores posteriores. La referencia mantiene el último diferencial observado. [Archivo de tasas del Tesoro](https://home.treasury.gov/interest-rates-data-csv-archive/)

| Horizonte (meses) | Pronósticos | RECM del modelo (pb) | RECM de la referencia (pb) | Cobertura del intervalo nominal del 90 % |
|---:|---:|---:|---:|---:|
| 1 | 60 | 32,45 | 32,31 | 43/60 (71,7 %) |
| 3 | 58 | 53,54 | 60,63 | 40/58 (69,0 %) |
| 6 | 55 | 65,68 | 86,59 | 39/55 (70,9 %) |

El modelo reduce la raíz del error cuadrático medio (RECM) a tres y seis meses, pero sus intervalos cubren menos del 90 % en los tres horizontes. Las cifras incluyen un ajuste con dinámica factorial no estacionaria. Los errores de horizontes superpuestos están correlacionados y la fuente recoge una edición histórica de los datos. Para ver cada fecha de estimación, realización y pronóstico, ejecute desde la raíz del repositorio

```bash
python -m tools.reference_validation.treasury_spread.backtest --details
```

### Pronósticos con información a partir de enero de 2025

Ampliamos los datos hasta noviembre de 2026 y mantuvimos el mismo modelo, los ocho vencimientos y la ventana de estimación creciente. Cada pronóstico usa únicamente las observaciones disponibles hasta su fecha de origen. La tabla incluye todas las fechas de origen desde enero de 2025 para las que ya se observó el diferencial al final del horizonte.

| Horizonte (meses) | Pronósticos | RECM del modelo (pb) | RECM de la referencia (pb) | Cobertura del 90 % del modelo | Cobertura del 90 % de la referencia |
|---:|---:|---:|---:|---:|---:|
| 1 | 22 | 26,14 | 20,74 | 18/22 | 22/22 |
| 3 | 20 | 41,28 | 25,63 | 18/20 | 20/20 |
| 6 | 17 | 52,07 | 40,28 | 15/17 | 17/17 |

Mantener el último diferencial observado produjo una RECM menor en los tres horizontes de esta muestra. A seis meses, el intervalo de esa referencia tuvo una amplitud media de 235,75 puntos básicos, frente a 145,89 para el modelo. Los dos valores que quedaron fuera del intervalo del modelo superaron su límite superior. Los 17 pronósticos se superponen y los cálculos usan una sola edición de los datos del Tesoro. Por ello, la cobertura observada estima con poca precisión la cobertura futura. Para reproducir la tabla e inspeccionar cada pronóstico, ejecute desde la raíz del repositorio

```bash
python -m tools.reference_validation.treasury_spread.holdout --details
```

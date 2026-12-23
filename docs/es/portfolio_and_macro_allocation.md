> 🇬🇧 [English](../portfolio_and_macro_allocation.md) · 🇪🇸 Español

# Análisis de Portafolios y Asignación Macro de Activos (`puremacro.portfolio`)

`puremacro.portfolio` proporciona un motor cuantitativo en NumPy/SciPy puro para
optimización de portafolios, asignación táctica por cuadrantes macroeconómicos,
atribución multifactorial, backtesting con costos de transacción y simulación
Monte Carlo de patrimonio y retiro:

1. **Filtrado de Covarianza y Optimización de Portafolios (`puremacro.portfolio.allocation`)**:
   - `shrink_covariance`: Contracción analítica de Ledoit-Wolf y filtrado espectral por Teoría de Matrices Aleatorias (Marčenko-Pastur).
   - `optimize_portfolio`: Punto de entrada unificado para `"max_sharpe"`, `"min_variance"`, `"target_return"`, `"equal_weight"`, `"risk_parity"` (Contribución Igualitaria al Riesgo), `"hrp"` (Paridad de Riesgo Jerárquica de López de Prado 2016), `"min_cvar"` (Mínimo CVaR de Rockafellar-Uryasev) y `"kelly"` (criterio de Kelly fraccional).
   - `markowitz_frontier`: Traza la frontera eficiente desde el portafolio de Mínima Varianza hacia arriba y devuelve el de Tangencia (Máximo Sharpe).
   - `black_litterman`: Equilibrio de mercado inverso combinado con vistas absolutas o relativas del inversionista (incluyendo niveles de confianza de Idzorek de 0 a 100%).
2. **Asignación por Regímenes Macroeconómicos y Atribución Factorial (`puremacro.portfolio.macro_regime`)**:
   - `classify_macro_quadrants`: Clasifica el crecimiento e inflación en los 4 cuadrantes macro clásicos (`Goldilocks`, `Reflation`, `Stagflation`, `Deflationary Bust`).
   - `all_weather_portfolio`: Construcción de portafolios All-Weather balanceados por riesgo entre regímenes macro o inclinados según probabilidades de régimen.
   - `factor_attribution`: Descomposición multifactorial OLS + Newey-West HAC de alfa y betas con exposiciones móviles y atribución del rendimiento.
3. **Backtesting con Rebalanceo Realista y Simulación Patrimonial (`puremacro.portfolio.backtest`)**:
   - `backtest_portfolio`: Simula pesos flotantes, rebalanceo periódico o por bandas de deriva (`drift_band`), costos de transacción en puntos base, caídas máximas (drawdowns) y hoja de diagnóstico visual de 3 paneles (`.plot()`).
   - `simulate_wealth_glidepath`: Simulador Monte Carlo paramétrico para acumulación (DCA) y desacumulación en el retiro (regla del 4%, probabilidad de ruina y gráficos de abanico). Los rendimientos anuales son extracciones lognormales independientes con la media y la volatilidad anualizadas del portafolio; la historia de rendimientos no se remuestrea.

---

## Convenciones

- **Unidades.** Los rendimientos son decimales por período (0.01 es 1%). `expected_return`, `volatility` y `sharpe_ratio` están anualizados; `cvar_95` es la pérdida en un período.
- **Períodos por año.** Si se omite `periods_per_year`, se lee de las fechas (252 con datos diarios, 52, 12, 4 o 1), con un aviso cuando no es 12. Los datos sin fechas cuentan como mensuales.
- **Covarianzas propias.** Junto a una matriz de rendimientos, `cov` es por período, que es lo que devuelve `shrink_covariance`; junto a un vector de rendimientos esperados anuales, es anual. `cov_units="annual"` o `"per_period"` indican otra cosa. La unidad nunca se adivina. Junto a rendimientos, un aviso señala cuándo los números parecen estar en la otra; sin ellos no hay con qué compararlos. `hierarchical_risk_parity(cov, is_cov=True)` también lee `cov` como anual, así que use `cov_units="per_period"` con la salida de `shrink_covariance`.
- **Black-Litterman.** `cov`, `Q` y `rf` comparten una sola unidad. Sin `periods_per_year` el resultado queda en esa unidad; con él, se anualiza como los demás.
- **Fechas y nombres.** Las series con `DatetimeIndex` o `PeriodIndex` se emparejan por fecha. Las fechas guardadas como texto, los años enteros y otras etiquetas no cuentan como fechas: esas series se emparejan en orden, con un aviso si sus etiquetas difieren, así que convierta antes el índice con `pd.to_datetime`. Los pesos, vistas y covarianzas con nombres se emparejan por activo. Los nombres desconocidos, las frecuencias incompatibles y los valores faltantes producen un error.
- **Efectivo.** Si los pesos suman menos de uno, el resto queda en efectivo y rinde `rf`, con un aviso.
- **Fallos.** Un `target_return` que ningún portafolio puede alcanzar produce un error, y los pesos de un optimizador que no convergió vienen con un `RuntimeWarning`.

---

## 1. Contracción de Covarianza, HRP, Paridad de Riesgo y Black-Litterman

```python
import numpy as np
import pandas as pd
from puremacro.portfolio import (
    shrink_covariance,
    optimize_portfolio,
    markowitz_frontier,
    hierarchical_risk_parity,
    black_litterman,
)

rng = np.random.default_rng(42)
dates = pd.date_range("2015-01-31", periods=120, freq=pd.offsets.MonthEnd())
returns = pd.DataFrame(
    rng.normal([0.008, 0.004, 0.005, 0.003], [0.045, 0.020, 0.035, 0.015], size=(120, 4)),
    index=dates,
    columns=["Equities", "Bonds", "Gold", "TIPS"],
)

cov_lw = shrink_covariance(returns, method="ledoit_wolf")
hrp_res = hierarchical_risk_parity(returns)
rp_res = optimize_portfolio(returns, method="risk_parity")
print(hrp_res.summary())
print(rp_res.summary())

# La covarianza y la vista son mensuales; periods_per_year=12 anualiza los resultados.
P = np.array([[1.0, -1.0, 0.0, 0.0]])  # Equities supera a Bonds en 4% anual
Q = np.array([0.04 / 12.0])
bl_res = black_litterman(
    cov_lw,
    market_weights=[0.50, 0.30, 0.10, 0.10],
    P=P,
    Q=Q,
    confidences=[0.70],
    asset_names=returns.columns,
    periods_per_year=12,
)
print(bl_res.summary())

# Una covarianza propia: aquí, solo de los dos últimos años
cov_recent = returns.iloc[-24:].cov()
mv_res = optimize_portfolio(returns, cov_recent, method="min_variance", cov_units="per_period")
print(mv_res.summary())
```

---

## 2. Clasificación de Cuadrantes Macro y Portafolio All-Weather

```python
from puremacro.portfolio import (
    classify_macro_quadrants,
    all_weather_portfolio,
    factor_attribution,
)

growth = pd.Series(rng.normal(2.2, 1.0, size=120), index=dates, name="gdp_growth")
inflation = pd.Series(rng.normal(2.5, 0.8, size=120), index=dates, name="cpi_inflation")

# "diff" clasifica por el cambio de cada serie; "zscore", "demean" y "hp", por su nivel
quadrants = classify_macro_quadrants(growth, inflation, method="diff")
print(quadrants.value_counts())

aw_res = all_weather_portfolio(returns, growth, inflation, classify_method="diff")
print(aw_res.summary())

factors = pd.DataFrame(
    rng.normal([0.006, 0.002], [0.030, 0.015], size=(120, 2)), index=dates, columns=["Market", "Value"]
)
attribution = factor_attribution(returns["Equities"], factors, hac_lags=4)
print(attribution.summary())
```

---

## 3. Backtesting con Rebalanceo y Simulación de Retiro

```python
from puremacro.portfolio import backtest_portfolio, simulate_wealth_glidepath

bt = backtest_portfolio(
    returns,
    weights=rp_res.weights,
    rebalance="quarterly",
    tc_bps=10.0,
)
print(bt.summary())

glide = simulate_wealth_glidepath(
    returns,
    weights=rp_res.weights,
    initial_wealth=500_000.0,
    horizon_years=30,
    annual_withdrawal=20_000.0,
    n_sims=500,
    seed=42,
)
print(glide.summary())
```

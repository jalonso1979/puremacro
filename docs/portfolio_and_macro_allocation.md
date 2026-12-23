> 🇬🇧 English · 🇪🇸 [Español](es/portfolio_and_macro_allocation.md)

# Practitioner & Hobbyist Portfolio Analysis & Macro Allocation (`puremacro.portfolio`)

`puremacro.portfolio` provides a pure-NumPy/SciPy quantitative portfolio optimization,
macro-quadrant tactical asset allocation, multi-factor attribution, realistic
rebalancing backtester, and Monte Carlo retirement/wealth glidepath engine:

1. **Covariance Denoising & Portfolio Optimization (`puremacro.portfolio.allocation`)**:
   - `shrink_covariance`: Analytical Ledoit-Wolf shrinkage and Random Matrix Theory (Marčenko-Pastur) eigenvalue denoising.
   - `optimize_portfolio`: Unified entry point supporting `"max_sharpe"`, `"min_variance"`, `"target_return"`, `"equal_weight"`, `"risk_parity"` (Equal Risk Contribution), `"hrp"` (López de Prado 2016 Hierarchical Risk Parity), `"min_cvar"` (Rockafellar-Uryasev Minimum Conditional Value-at-Risk), and `"kelly"` (fractional Kelly criterion).
   - `markowitz_frontier`: Traces the efficient frontier from the Minimum-Variance portfolio upwards and returns the Tangency (Max-Sharpe) portfolio.
   - `black_litterman`: Reverse-optimized market equilibrium prior blended with absolute or relative macro/investor views (including Idzorek 0–100% view confidences).
2. **Macro-Regime Tactical Allocation & Factor Attribution (`puremacro.portfolio.macro_regime`)**:
   - `classify_macro_quadrants`: Classifies growth and inflation dynamics into the 4 classic macro quadrants (`Goldilocks`, `Reflation`, `Stagflation`, `Deflationary Bust`).
   - `all_weather_portfolio`: Bridgewater-style All-Weather regime-balanced allocation or probability-tilted macro allocation across the 4 macro quadrants.
   - `factor_attribution`: Multi-factor OLS + Newey-West HAC alpha/beta decomposition with rolling factor exposures and return attribution.
3. **Realistic Rebalancing Backtester & Wealth Glidepath (`puremacro.portfolio.backtest`)**:
   - `backtest_portfolio`: Tracks drifting weights, calendar or corridor (`drift_band`) rebalancing, proportional transaction costs in basis points, underwater drawdowns, and a 3-panel Tear Sheet (`.plot()`).
   - `simulate_wealth_glidepath`: Parametric Monte Carlo simulator for accumulation (DCA) and retirement decumulation (Safe Withdrawal Rate / 4% rule ruin probability and fan charts). Annual returns are independent lognormal draws with the portfolio's annualized mean and volatility; the return history is not resampled.

---

## Conventions

- **Units.** Returns are decimals per period (0.01 is 1%). `expected_return`, `volatility` and `sharpe_ratio` are annualized; `cvar_95` is the loss over one period.
- **Periods per year.** When `periods_per_year` is omitted it is read off the dates (252 for daily data, 52, 12, 4 or 1), with a warning when it is not 12. Data without dates count as monthly.
- **Supplied covariances.** Next to a matrix of returns, `cov` is per period, which is what `shrink_covariance` returns; next to a vector of annual expected returns it is annual. `cov_units="annual"` or `"per_period"` states it otherwise. The unit is never guessed. Next to returns, a warning says when the numbers look like the other one; without returns there is nothing to compare them with. `hierarchical_risk_parity(cov, is_cov=True)` also reads `cov` as annual, so pass `cov_units="per_period"` with the output of `shrink_covariance`.
- **Black-Litterman.** `cov`, `Q` and `rf` share one unit. Without `periods_per_year` the result stays in that unit; with it, the result is annualized like the others.
- **Dates and names.** Series with a `DatetimeIndex` or `PeriodIndex` are paired by date. Dates stored as text, integer years and other labels are not: those series are paired in order, with a warning when their labels differ, so convert the index with `pd.to_datetime` first. Named weights, views and covariances are matched by asset name. Unknown names, incompatible frequencies and missing values raise an error.
- **Cash.** Weights that sum to less than one leave the rest in cash earning `rf`, with a warning.
- **Failures.** A `target_return` that no portfolio can reach raises an error, and weights from an optimizer that did not converge come with a `RuntimeWarning`.

---

## 1. Covariance Shrinkage, HRP, Risk Parity & Black-Litterman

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

# 1a. Random Matrix Theory (Marčenko-Pastur) or Ledoit-Wolf covariance shrinkage
cov_lw = shrink_covariance(returns, method="ledoit_wolf")

# 1b. Hierarchical Risk Parity (HRP) & Equal Risk Contribution (Risk Parity)
hrp_res = hierarchical_risk_parity(returns)
rp_res = optimize_portfolio(returns, method="risk_parity")
print(hrp_res.summary())
print(rp_res.summary())

# 1c. Black-Litterman with investor/macro views. The covariance and the view are
#     monthly; periods_per_year=12 annualizes the results.
P = np.array([[1.0, -1.0, 0.0, 0.0]])  # Equities outperform Bonds by 4% annualized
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

# 1d. A covariance of your own: here, from the last two years only
cov_recent = returns.iloc[-24:].cov()
mv_res = optimize_portfolio(returns, cov_recent, method="min_variance", cov_units="per_period")
print(mv_res.summary())
```

---

## 2. Macro-Quadrant Classification & All-Weather Portfolio

```python
from puremacro.portfolio import (
    classify_macro_quadrants,
    all_weather_portfolio,
    factor_attribution,
)

growth = pd.Series(rng.normal(2.2, 1.0, size=120), index=dates, name="gdp_growth")
inflation = pd.Series(rng.normal(2.5, 0.8, size=120), index=dates, name="cpi_inflation")

# "diff" classifies by the change of each series; "zscore", "demean" and "hp" by its level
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

## 3. Rebalancing Backtest Tear Sheet & Retirement Wealth Glidepath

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

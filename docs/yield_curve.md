> 🇬🇧 English · 🇪🇸 [Español](es/yield_curve.md)

# Dynamic Nelson–Siegel & Svensson Yield-Curve Models

`puremacro.asset_pricing.yield_curve` implements parametric factor loadings, two-step cross-sectional OLS + VAR(1) estimation (Diebold & Li 2006), state-space maximum likelihood via the Kalman filter (Diebold, Rudebusch & Aruoba 2006), and multi-horizon yield-curve forecasting. The runtime requires only NumPy, SciPy, and pandas (with Matplotlib imported lazily only inside `.plot()`).

## Factor Loadings

For maturity $\tau > 0$ and decay rate $\lambda > 0$, the three Nelson–Siegel (1987) basis functions represent **level**, **slope**, and **curvature**:

$$y_t(\tau) = \beta_{1t} + \beta_{2t}\left(\frac{1 - e^{-\lambda \tau}}{\lambda \tau}\right) + \beta_{3t}\left(\frac{1 - e^{-\lambda \tau}}{\lambda \tau} - e^{-\lambda \tau}\right) + \varepsilon_t(\tau)$$

Svensson (1994) appends a fourth curvature term governed by a second decay rate $\lambda_2 > 0$:

$$y_t(\tau) = \beta_{1t} + \beta_{2t}\left(\frac{1 - e^{-\lambda_1 \tau}}{\lambda_1 \tau}\right) + \beta_{3t}\left(\frac{1 - e^{-\lambda_1 \tau}}{\lambda_1 \tau} - e^{-\lambda_1 \tau}\right) + \beta_{4t}\left(\frac{1 - e^{-\lambda_2 \tau}}{\lambda_2 \tau} - e^{-\lambda_2 \tau}\right) + \varepsilon_t(\tau)$$

At $\tau \to 0^+$, the Nelson–Siegel loadings converge to $(1, 1, 0)$ (instantaneous short rate equals $\beta_{1t} + \beta_{2t}$); at $\tau \to \infty$, they converge to $(1, 0, 0)$ (long rate equals $\beta_{1t}$). Small-argument evaluation uses a sixth-order Taylor expansion for $\lambda\tau < 10^{-2}$ to avoid floating-point cancellation near $\tau \to 0^+$.

With maturities in months, Diebold & Li (2006) set $\lambda = 0.0609$, which places the maximum curvature loading at 30 months on the standard 3-to-120 month Treasury schedule (the exact continuous argmax of $(1 - e^{-x})/x - e^{-x}$ satisfies $e^{x^*} = 1 + x^* + (x^*)^2$, giving $x^* \approx 1.79328$ and $\tau^* = x^* / 0.0609 \approx 29.45$ months; an exact continuous 30-month peak corresponds to $\lambda = x^* / 30 \approx 0.05978$).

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

## Two-Step Estimation (Diebold & Li 2006) and Forecasting

`fit_dns(..., method="two_step")` extracts period-by-period latent factors $\hat{f}_t$ by cross-sectional OLS at fixed `lam`, then fits `VAR(1)` (via `puremacro.var.estimate.estimate_var`) or independent per-factor `AR(1)` dynamics (`factor_dynamics="var1" | "ar1"`). `forecast_dns(res, horizon)` iterates $\hat{f}_{T+h|T} = \hat{c} + \hat{A}\hat{f}_{T+h-1|T}$ forward and maps factors back to yields $\hat{y}_{T+h|T} = \Lambda(\hat{\lambda})\hat{f}_{T+h|T}$.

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

## State-Space Kalman ML (Diebold, Rudebusch & Aruoba 2006)

`fit_dns(..., method="kalman")` estimates the joint state-space system $(\lambda, A, \mu, Q, H)$ by Gaussian maximum likelihood using `puremacro.state_space.kalman_filter` and `kalman_smoother` with exact stationary initialization $(a_0 = \mu, P_0 = \operatorname{dlyap}(A, Q))$, diagonal measurement-error covariance $H$, and Cholesky-parameterized $Q$.

```python
res_kf = fit_dns(yields_df, taus, lam=0.0609, method="kalman", factor_dynamics="var1")
print("Kalman status:", res_kf.status, "lam_hat:", round(res_kf.lam, 5), "loglik:", round(res_kf.loglik, 2))
print(res_kf.to_frame("loadings").round(4))
```

## Diagnostics, Validation, and Scope Limits

- **Fail-closed validation**: Non-positive or duplicate maturities, non-finite yields (naming offending columns), unsorted or duplicate `DatetimeIndex` rows, insufficient observations (`T < K + 3` for `VAR(1)`), and invalid $\lambda$ values raise `ValueError` without silent row dropping.
- **Explicit status**: `res.status` distinguishes `"ok"` (converged, stationary $\rho(A) < 1$), `"nonstationary_factors"` ($\rho(A) \ge 1$), `"boundary_stationarity"` ($\rho(A)$ pinned near the unit circle in Kalman ML), and `"not_converged"`.
- **Reporting & plotting**: Both `DNSResult` and `DNSForecastResult` expose `.summary()`, `.to_frame()`, `.to_markdown()`, `.to_latex()`, `.to_typst()`, and `.plot()`.
- **Methodological scope**: Assumes a constant factor loading decay rate $\lambda$ over the sample, stationary Gaussian transition dynamics for Kalman exact initialization, and complete (non-missing) yield panels.

## A prediction interval for a change in slope

In 7.0.0rc1, `forecast_contrast` measures how much the ten-year minus three-month spread may change between forecast months one and six. The columns hold maturity weights and the index gives periods after the last observation.

```python
weights = pd.DataFrame({"y_120m": [1.0, -1.0], "y_3m": [-1.0, 1.0]}, index=[6, 1])
change = res_ts.forecast_contrast(weights, level=0.90)
print(change.summary())
print(change.to_frame()[["initial_state_variance", "innovation_variance", "measurement_variance"]])
latent = res_ts.forecast_contrast(weights, observed=False)
assert latent.mean == change.mean and latent.std <= change.std
```

The prediction accounts for covariance across maturities and dates. `observed=True` includes measurement noise at each date. A Kalman fit propagates uncertainty in the last filtered state. A two-step fit treats that state as known. The Gaussian interval conditions on fitted parameters. The December technical report derives the variance and illustrates it with the original Treasury backtest. [Technical report](https://www.researchgate.net/publication/418776106)

When the maturities and decay rates produce nearly identical factor loadings, `fit_dns` raises `ValueError`. This can occur with two nearly equal Svensson decay rates. Check the maturity range and the decay pair before using a forecast interval. The same check applies when forecasting from a previously saved fit.

## Held-out US Treasury spreads

This exercise forecasts the ten-year minus three-month spread using eight maturities of the US Treasury par curve. The sample contains the last published observation of each month from January 2015 through December 2024. The first fit uses 60 months ending in December 2019. Each month the training sample expands and the forecasts are scored against subsequent observations. The benchmark carries forward the latest observed spread. [US Treasury rate archive](https://home.treasury.gov/interest-rates-data-csv-archive/)

| Horizon (months) | Forecasts | Model RMSE (bp) | Last-spread RMSE (bp) | Coverage of nominal 90% interval |
|---:|---:|---:|---:|---:|
| 1 | 60 | 32.45 | 32.31 | 43/60 (71.7%) |
| 3 | 58 | 53.54 | 60.63 | 40/58 (69.0%) |
| 6 | 55 | 65.68 | 86.59 | 39/55 (70.9%) |

The model reduced root mean squared error at three and six months, but its intervals undercovered at every horizon. The table includes one fit with nonstationary factor dynamics. Forecast errors overlap at longer horizons, and the source is a historical data vintage. From the repository root, inspect each forecast origin, outcome and prediction with

```bash
python -m tools.reference_validation.treasury_spread.backtest --details
```

### Forecasts made with data from January 2025 onward

Keeping the same model, eight maturities and expanding estimation window, we extended the data through November 2026. Each forecast uses only observations through its origin. The table includes every origin from January 2025 for which the spread was subsequently observed.

| Horizon (months) | Forecasts | Model RMSE (bp) | Last-spread RMSE (bp) | Model 90% coverage | Last-spread 90% coverage |
|---:|---:|---:|---:|---:|---:|
| 1 | 22 | 26.14 | 20.74 | 18/22 | 22/22 |
| 3 | 20 | 41.28 | 25.63 | 18/20 | 20/20 |
| 6 | 17 | 52.07 | 40.28 | 15/17 | 17/17 |

Carrying forward the last spread gave lower RMSE at all three horizons in this sample. At six months its interval averaged 235.75 basis points wide, compared with 145.89 for the model. The model missed two outcomes, both above its upper bound. The 17 forecasts overlap and use a single Treasury data vintage, so the observed coverage is an imprecise guide to future coverage. Reproduce the table and inspect the dated forecasts from the repository root.

```bash
python -m tools.reference_validation.treasury_spread.holdout --details
```

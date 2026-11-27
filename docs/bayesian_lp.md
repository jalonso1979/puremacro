> 🇬🇧 English · 🇪🇸 [Español](es/bayesian_lp.md)

# Bayesian Local Projections

`puremacro.lp.bayesian` implements **Bayesian Local Projections (BLP)** following **Ferreira, Miranda-Agrippino, and Ricco (2023/2025, *The Review of Economics and Statistics*)**.

Standard local projections (Jordà 2005) estimate impulse responses directly horizon by horizon without imposing a parametric VAR law of motion, making them robust to dynamic misspecification. However, in typical macroeconomic sample sizes, unrestricted horizon-by-horizon regressions suffer from high sampling variance and erratic oscillations at medium and long horizons. Conversely, an iterated Vector Autoregression (VAR) achieves much lower variance by pooling cross-equation information, at the risk of misspecification bias if the true data-generating process is not a finite-order VAR.

Bayesian Local Projections bridge both estimators through an **informative conjugate prior centred on the VAR-iterated projection**:
- When the shrinkage parameter $\lambda_h \to 0$, the posterior collapses onto the **VAR-implied impulse response function**.
- When $\lambda_h \to \infty$ (diffuse prior), the posterior reproduces the **unrestricted OLS local projection** (`puremacro.lp.lp_hac`).
- With `prior_lambda="ml"` (default), each horizon $h$ selects $\lambda_h$ data-dependently by maximizing the closed-form **marginal likelihood**.

---

## 1. Econometric Specification

For each horizon $h \in \{0, 1, \dots, H\}$, the direct local projection equation is

$$y_{t+h} - y_{t-1} = X_t' b_h + u_{t+h}^{(h)}, \qquad u_{t+h}^{(h)} \mid \sigma_h^2 \sim \mathcal{N}(0, \sigma_h^2),$$

where $X_t = [1,\; x_t,\; x_{t-1}, y_{t-1}, w_{t-1},\; \dots,\; x_{t-p}, y_{t-p}, w_{t-p},\; w_t]'$ collects the constant, the contemporaneous shock $x_t$, $p$ lags of $(x, y, w)$, and contemporaneous controls $w_t$. The coefficient on $x_t$ ($b_{h,1}$) is the impulse response $\beta_h$.

### Conjugate Normal–Inverse-Gamma Prior

At each horizon $h$, the regression parameters $(b_h, \sigma_h^2)$ carry a conjugate Normal–Inverse-Gamma prior:

$$\sigma_h^2 \sim \mathcal{IG}\!\left(\frac{\underline{\nu}_h}{2},\; \frac{\underline{s}_h}{2}\right), \qquad b_h \mid \sigma_h^2 \sim \mathcal{N}\!\left(\underline{b}_h,\; \sigma_h^2 \lambda_h^2 \underline{\Omega}_h\right),$$

where:
- $\underline{b}_h$ is obtained by iterating forward an auxiliary reduced-form VAR($p_{\text{var}}$) on $[w_t', x_t, y_t]'$ (estimated on the initial `training_fraction` pre-sample when positive, or on the full sample when `training_fraction=0.0`) and conditioning on $(w_t, x_t)$ under a recursive identification ordering $[w_t', x_t, y_t]'$.
- $\underline{\Omega}_h$ is a scale-invariant Minnesota-style diagonal prior variance matrix scaled by univariate AR($p_{\text{var}}$) residual variances with $1/\ell^2$ lag decay, so rescaling $y \mapsto c \cdot y$ scales the IRF by $c$ while keeping the marginal-likelihood optimum $\lambda_h$ invariant.
- $\underline{\nu}_h = 4$ and $\underline{s}_h = (\underline{\nu}_h - 2)\hat{\sigma}_{h,\text{var}}^2$ match the VAR-implied $h$-step conditional forecast error variance.

### Marginal Likelihood and Posterior Inference

Integrating out $(b_h, \sigma_h^2)$ analytically yields a closed-form multivariate Student-$t$ marginal likelihood:

$$Y_h \mid \lambda_h \sim t_{\underline{\nu}_h}\!\left(X_h \underline{b}_h,\;\; \frac{\underline{s}_h}{\underline{\nu}_h}\left(I_{T_h} + \lambda_h^2 X_h \underline{\Omega}_h X_h'\right)\right).$$

When `prior_lambda="ml"`, `bayesian_lp` maximizes $\log p(Y_h \mid \lambda_h)$ per horizon via a log-spaced grid over $[10^{-4}, 10^4]$ followed by bounded scalar refinement. The marginal posterior of $b_h \mid Y_h$ is multivariate Student-$t$ with $\overline{\nu}_h = \underline{\nu}_h + T_h$ degrees of freedom, providing closed-form posterior means, standard errors, and credible intervals without requiring MCMC (with optional IID posterior draws via `n_draws > 0`).

---

## 2. Quickstart Example

```python
import numpy as np
import pandas as pd
from puremacro.lp.bayesian import bayesian_lp

# Synthetic VAR(2) data with a control series
rng = np.random.default_rng(42)
T = 180
w = np.zeros(T)
x = np.zeros(T)
y = np.zeros(T)
for t in range(2, T):
    w[t] = 0.4 * w[t - 1] + 0.5 * rng.standard_normal()
    x[t] = 0.3 * x[t - 1] + 0.2 * w[t] + 0.7 * rng.standard_normal()
    y[t] = 0.6 * y[t - 1] - 0.15 * y[t - 2] + 0.45 * x[t] + 0.2 * x[t - 1] + 0.4 * rng.standard_normal()

dates = pd.date_range("1980-01-01", periods=T, freq="QS")
y_ser = pd.Series(y, index=dates, name="output")
x_ser = pd.Series(x, index=dates, name="shock")
controls = pd.DataFrame({"inflation": w}, index=dates)

# Empirical-Bayes BLP with marginal-likelihood lambda_h selection
res = bayesian_lp(
    y_ser,
    x_ser,
    horizons=12,
    lags=4,
    controls=controls,
    prior_lambda="ml",
    training_fraction=0.2,
    n_draws=500,
    seed=123,
)

print(res.summary())
print(res[["h", "beta", "se", "lo", "hi", "lambda", "var_irf"]].head())
```

---

## 3. Interpolating Between the VAR Prior and OLS LP

Fixing `prior_lambda` explicitly moves smoothly between the iterated VAR prior (`prior_lambda -> 0`) and the unrestricted OLS local projection (`prior_lambda -> inf`):

```python
from puremacro.lp import lp_hac

res_var = bayesian_lp(y_ser, x_ser, horizons=8, lags=2, controls=controls, prior_lambda=1e-6)
res_ols = bayesian_lp(y_ser, x_ser, horizons=8, lags=2, controls=controls, prior_lambda=1e8)
ref_jorda = lp_hac(pd.DataFrame({"y": y_ser, "x": x_ser, "w": w}, index=dates), y="y", x="x", controls=["w"], horizons=range(9), n_lags=2)

print("Max diff vs VAR prior (lambda=1e-6):", np.max(np.abs(res_var.point - res_var.var_irf)))
print("Max diff vs OLS LP    (lambda=1e8) :", np.max(np.abs(res_ols.point - ref_jorda.point)))
```

---

## 4. API Reference

```text
bayesian_lp(
    y,
    shock,
    *,
    horizons=20,
    lags=4,
    controls=None,
    prior_lambda="ml",
    var_prior_lags=None,
    training_fraction=0.0,
    n_draws=0,
    seed=0,
    alpha=0.10,
    n_lags=None,
    horizon=None,
    ci=None,
    allow_index_gaps=False,
) -> BayesianLPResult
```

### Result Interface (`BayesianLPResult`)

`BayesianLPResult` subclasses `LPResult` (`pandas.DataFrame`) and provides:
- **Columns**: `h`, `beta` (posterior mean IRF), `se` (posterior SD), `lo`, `hi` (marginal Student-$t$ credible bands), `lambda` ($\lambda_h$), `log_ml` ($\log p(Y_h \mid \lambda_h)$), `var_irf` (prior VAR IRF), `t`.
- **Attributes**: `status`, `lambda_h`, `log_ml` (total), `log_ml_by_horizon`, `var_irf`, `ols_beta`, `var_prior_lags`, `training_fraction`, `n_train`, `n_obs`, `draws` (shape `(n_draws, H_num)` when `n_draws > 0`), `prior_by_horizon`, `var_coefs`.
- **Methods**: `.summary()`, `.to_frame()`, `.plot()`, `.to_markdown()`, `.to_latex()`, `.to_typst()`.
